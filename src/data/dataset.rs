//! Processed split/scaler persistence and loading. Add framework-specific Dataset types here later.

use std::path::Path;

use anyhow::{bail, Context, Result};
use ndarray::{Array2, ArrayView2};
use serde::{Deserialize, Serialize};

use crate::utils::io::{read_json, write_json};

#[derive(Debug, Clone)]
pub struct DatasetSplit {
    pub x: Array2<f64>,
    pub y: Vec<usize>,
}

impl DatasetSplit {
    pub fn len(&self) -> usize {
        self.y.len()
    }

    pub fn is_empty(&self) -> bool {
        self.y.is_empty()
    }

    /// Copy the selected rows into a new split (used for mini-batches).
    pub fn subset(&self, indices: &[usize]) -> DatasetSplit {
        let mut x = Array2::zeros((indices.len(), self.x.ncols()));
        let mut y = Vec::with_capacity(indices.len());
        for (new_row, &old_row) in indices.iter().enumerate() {
            for col in 0..self.x.ncols() {
                x[[new_row, col]] = self.x[[old_row, col]];
            }
            y.push(self.y[old_row]);
        }
        DatasetSplit { x, y }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StandardScaler {
    pub mean: Vec<f64>,
    pub std: Vec<f64>,
}

impl StandardScaler {
    pub fn fit(x: ArrayView2<'_, f64>) -> Result<Self> {
        if x.nrows() == 0 || x.ncols() == 0 {
            bail!("Cannot fit scaler on empty data");
        }
        let n = x.nrows() as f64;
        let mut mean = vec![0.0; x.ncols()];
        let mut std = vec![0.0; x.ncols()];
        for col in 0..x.ncols() {
            let m = x.column(col).iter().sum::<f64>() / n;
            let variance = x
                .column(col)
                .iter()
                .map(|value| (value - m).powi(2))
                .sum::<f64>()
                / n;
            mean[col] = m;
            let sd = variance.sqrt();
            std[col] = if sd < 1e-12 { 1.0 } else { sd };
        }
        Ok(Self { mean, std })
    }

    pub fn n_features(&self) -> usize {
        self.mean.len()
    }

    pub fn transform(&self, x: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        if x.ncols() != self.mean.len() {
            bail!("Expected {} features, got {}", self.mean.len(), x.ncols());
        }
        let mut out = Array2::zeros((x.nrows(), x.ncols()));
        for row in 0..x.nrows() {
            for col in 0..x.ncols() {
                out[[row, col]] = (x[[row, col]] - self.mean[col]) / self.std[col];
            }
        }
        Ok(out)
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct SplitFile {
    x: Vec<Vec<f64>>,
    y: Vec<usize>,
    mean: Vec<f64>,
    std: Vec<f64>,
}

pub fn save_split(path: &Path, split: &DatasetSplit, scaler: &StandardScaler) -> Result<()> {
    let file = SplitFile {
        x: split.x.rows().into_iter().map(|row| row.to_vec()).collect(),
        y: split.y.clone(),
        mean: scaler.mean.clone(),
        std: scaler.std.clone(),
    };
    write_json(path, &file)?;
    // Parquet twin next to the canonical JSON (queryable columnar export;
    // JSON remains the format existing loaders read).
    let parquet_path = path.with_extension("parquet");
    save_split_parquet(&parquet_path, split, scaler)
        .with_context(|| format!("writing Parquet twin {}", parquet_path.display()))
}

/// Write a processed split as Parquet: columns `f0..f{n-1}` (Float64) plus
/// `target` (Int64); scaler mean/std ride along as file key-value metadata.
pub fn save_split_parquet(
    path: &Path,
    split: &DatasetSplit,
    scaler: &StandardScaler,
) -> Result<()> {
    use arrow_array::{Float64Array, Int64Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use parquet::arrow::ArrowWriter;
    use parquet::file::metadata::KeyValue;
    use parquet::file::properties::WriterProperties;
    use std::sync::Arc;

    let n_features = split.x.ncols();
    let mut fields: Vec<Field> = (0..n_features)
        .map(|i| Field::new(format!("f{i}"), DataType::Float64, false))
        .collect();
    fields.push(Field::new("target", DataType::Int64, false));
    let schema = Arc::new(Schema::new(fields));
    let mut columns: Vec<Arc<dyn arrow_array::Array>> = (0..n_features)
        .map(|col| {
            Arc::new(
                Float64Array::from(
                    split.x.column(col).iter().copied().collect::<Vec<_>>(),
                ),
            ) as Arc<dyn arrow_array::Array>
        })
        .collect();
    columns.push(Arc::new(
        Int64Array::from(split.y.iter().map(|&v| v as i64).collect::<Vec<_>>()),
    ));
    let batch = RecordBatch::try_new(schema.clone(), columns)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let file = std::fs::File::create(path)?;
    let properties = WriterProperties::builder()
        .set_key_value_metadata(Some(vec![
            KeyValue::new(
                "scaler_mean".to_string(),
                serde_json::to_string(&scaler.mean)?,
            ),
            KeyValue::new(
                "scaler_std".to_string(),
                serde_json::to_string(&scaler.std)?,
            ),
        ]))
        .build();
    let mut writer = ArrowWriter::try_new(file, schema, Some(properties))?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(())
}

/// Load a split written by [`save_split_parquet`], including its scaler.
pub fn load_split_parquet(path: &Path) -> Result<(DatasetSplit, StandardScaler)> {
    use arrow_array::{Array, Float64Array, Int64Array};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    let file = std::fs::File::open(path)
        .with_context(|| format!("opening Parquet split {}", path.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let metadata = builder.metadata().clone();
    let mut reader = builder.build()?;
    let mut feature_columns: Vec<Vec<f64>> = Vec::new();
    let mut y: Vec<usize> = Vec::new();
    let mut n_features = 0usize;
    while let Some(batch) = reader.next() {
        let batch = batch?;
        n_features = batch.num_columns() - 1;
        if feature_columns.is_empty() {
            feature_columns = vec![Vec::new(); n_features];
        }
        for col in 0..n_features {
            let values = batch
                .column(col)
                .as_any()
                .downcast_ref::<Float64Array>()
                .ok_or_else(|| anyhow::anyhow!("Parquet column f{col} is not Float64"))?;
            feature_columns[col].extend(
                values
                    .iter()
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(|| anyhow::anyhow!("null feature value in parquet column f{col}"))?,
            );
        }
        let targets = batch
            .column(n_features)
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or_else(|| anyhow::anyhow!("Parquet target column is not Int64"))?;
        y.extend(targets.iter().map(|v| v.unwrap_or_default() as usize));
    }
    if y.is_empty() || n_features == 0 {
        bail!("Parquet split has no rows or no features");
    }
    let mut x = Array2::zeros((y.len(), n_features));
    for (row, values) in feature_columns.iter().enumerate() {
        for (r, value) in values.iter().enumerate() {
            x[[r, row]] = *value;
        }
    }
    let kv = metadata
        .file_metadata()
        .key_value_metadata()
        .cloned()
        .unwrap_or_default();
    let get_meta = |key: &str| -> Result<Vec<f64>> {
        let raw = kv
            .iter()
            .find(|entry| entry.key == key)
            .and_then(|entry| entry.value.as_deref())
            .ok_or_else(|| anyhow::anyhow!("Parquet metadata missing {key}"))?;
        Ok(serde_json::from_str(raw)?)
    };
    let scaler = StandardScaler {
        mean: get_meta("scaler_mean")?,
        std: get_meta("scaler_std")?,
    };
    Ok((DatasetSplit { x, y }, scaler))
}

fn read_split_file(path: &Path) -> Result<SplitFile> {
    if !path.exists() {
        bail!(
            "Processed split not found: {}. Run `cargo run --release -- preprocess` first.",
            path.display()
        );
    }
    read_json(path)
}

pub fn load_split(path: &Path) -> Result<DatasetSplit> {
    let file = read_split_file(path)?;
    if file.x.len() != file.y.len() {
        bail!(
            "Processed split has mismatched x/y rows: {}",
            path.display()
        );
    }
    let Some(first_row) = file.x.first() else {
        bail!("Processed split has no rows: {}", path.display());
    };
    let n_features = first_row.len();
    if n_features == 0 || file.x.iter().any(|row| row.len() != n_features) {
        bail!(
            "Processed split has invalid or ragged feature rows: {}",
            path.display()
        );
    }
    if file.x.iter().flatten().any(|value| !value.is_finite()) {
        bail!(
            "Processed split contains non-finite features: {}",
            path.display()
        );
    }
    let flat: Vec<f64> = file.x.into_iter().flatten().collect();
    let x = Array2::from_shape_vec((file.y.len(), n_features), flat)
        .with_context(|| format!("Invalid split shape in {}", path.display()))?;
    Ok(DatasetSplit { x, y: file.y })
}

pub fn load_scaler(processed_dir: &Path) -> Result<StandardScaler> {
    let path = processed_dir.join("train.json");
    let file = read_split_file(&path)?;
    if file.mean.is_empty() || file.mean.len() != file.std.len() {
        bail!("Invalid scaler in {}", path.display());
    }
    if file.mean.iter().any(|value| !value.is_finite())
        || file
            .std
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
    {
        bail!("Invalid scaler values in {}", path.display());
    }
    Ok(StandardScaler {
        mean: file.mean,
        std: file.std,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parquet_twin_roundtrips_split_and_scaler() {
        let split = DatasetSplit {
            x: Array2::from_shape_vec((3, 2), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap(),
            y: vec![0, 1, 1],
        };
        let scaler = StandardScaler {
            mean: vec![3.0, 4.0],
            std: vec![2.0, 2.0],
        };
        let temp = tempfile::tempdir().unwrap();
        let json_path = temp.path().join("train.json");
        save_split(&json_path, &split, &scaler).unwrap();
        let parquet_path = temp.path().join("train.parquet");
        assert!(parquet_path.exists(), "save_split must write the parquet twin");
        let (loaded, loaded_scaler) = load_split_parquet(&parquet_path).unwrap();
        assert_eq!(loaded.y, split.y);
        assert_eq!(loaded.x, split.x);
        assert_eq!(loaded_scaler, scaler);
        // JSON twin still loads through the canonical path.
        let from_json = load_split(&json_path).unwrap();
        assert_eq!(from_json.x, split.x);
    }
}

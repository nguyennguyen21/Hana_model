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
    write_json(path, &file)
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

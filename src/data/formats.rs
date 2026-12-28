//! Tabular data readers/writers: CSV, JSON and Parquet.
//!
//! Every reader produces a [`RawTable`] where missing cells are `None` so the
//! quality checks (missing values, outliers, duplicates) can run on any format.

use std::fs::File;
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DataFormat {
    Csv,
    Json,
    Parquet,
}

/// Column-oriented raw table with missing cells represented as `None`.
#[derive(Debug, Clone)]
pub struct RawTable {
    pub headers: Vec<String>,
    pub rows: Vec<Vec<Option<f64>>>,
    /// Starting physical source line for each CSV record (header is line 1).
    /// `None` for formats without meaningful source line numbers.
    pub source_lines: Option<Vec<usize>>,
}

impl RawTable {
    pub fn n_rows(&self) -> usize {
        self.rows.len()
    }

    pub fn column_index(&self, name: &str) -> Option<usize> {
        self.headers.iter().position(|header| header == name)
    }
}

pub fn detect_format(path: &Path, explicit: Option<&str>) -> Result<DataFormat> {
    if let Some(explicit) = explicit {
        return match explicit.to_ascii_lowercase().as_str() {
            "csv" => Ok(DataFormat::Csv),
            "json" => Ok(DataFormat::Json),
            "parquet" | "pq" => Ok(DataFormat::Parquet),
            other => bail!("Unsupported data format '{other}' (expected csv, json or parquet)"),
        };
    }
    let ext = path
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "csv" | "tsv" => Ok(DataFormat::Csv),
        "json" => Ok(DataFormat::Json),
        "parquet" | "pq" => Ok(DataFormat::Parquet),
        other => bail!(
            "Cannot infer data format from '{}' (expected .csv, .json or .parquet)",
            other
        ),
    }
}

pub fn load_table(path: &Path, format: DataFormat) -> Result<RawTable> {
    if !path.exists() {
        bail!("Data file not found: {}", path.display());
    }
    match format {
        DataFormat::Csv => load_csv(path),
        DataFormat::Json => load_json(path),
        DataFormat::Parquet => load_parquet(path),
    }
}

fn parse_cell(raw: &str, row_number: usize, column: &str) -> Result<Option<f64>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.eq_ignore_ascii_case("na") || trimmed.eq_ignore_ascii_case("null") {
        return Ok(None);
    }
    let value: f64 = trimmed.parse().map_err(|_| {
        anyhow!("Row {row_number}: column '{column}' must be numeric, got '{trimmed}'")
    })?;
    // Preserve IEEE non-finite values so the quality engine can report the
    // exact record/column instead of collapsing them into missing values.
    let _ = (row_number, column);
    Ok(Some(value))
}

fn load_csv(path: &Path) -> Result<RawTable> {
    let mut reader = csv::ReaderBuilder::new()
        .has_headers(true)
        .from_path(path)
        .with_context(|| format!("Failed to open CSV {}", path.display()))?;
    let headers: Vec<String> = reader
        .headers()
        .context("Failed to read CSV header")?
        .iter()
        .map(|header| header.trim().to_string())
        .collect();
    if headers.is_empty() {
        bail!("CSV has no columns: {}", path.display());
    }
    let mut rows = Vec::new();
    let mut source_lines = Vec::new();
    for (row_index, record) in reader.records().enumerate() {
        let row_number = row_index + 2;
        let record = record.with_context(|| format!("Failed to read CSV row {row_number}"))?;
        source_lines.push(
            record
                .position()
                .map(|position| position.line() as usize)
                .unwrap_or(row_number),
        );
        let mut values = Vec::with_capacity(headers.len());
        for (col, header) in headers.iter().enumerate() {
            let raw = record.get(col).unwrap_or("");
            values.push(parse_cell(raw, row_number, header)?);
        }
        rows.push(values);
    }
    Ok(RawTable {
        headers,
        rows,
        source_lines: Some(source_lines),
    })
}

fn json_cell(value: &Value, row_number: usize, column: &str) -> Result<Option<f64>> {
    match value {
        Value::Null => Ok(None),
        Value::Number(number) => {
            let parsed = number
                .as_f64()
                .ok_or_else(|| anyhow!("Row {row_number}: column '{column}' is not a number"))?;
            if !parsed.is_finite() {
                bail!("Row {row_number}: column '{column}' is not finite");
            }
            Ok(Some(parsed))
        }
        Value::String(text) => parse_cell(text, row_number, column),
        other => bail!("Row {row_number}: column '{column}' has unsupported JSON value {other}"),
    }
}

fn load_json(path: &Path) -> Result<RawTable> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("Failed to read JSON {}", path.display()))?;
    let value: Value =
        serde_json::from_str(&text).with_context(|| format!("Invalid JSON {}", path.display()))?;

    match value {
        // Column-oriented: {"f0": [..], "f1": [..], "target": [..]}
        Value::Object(map) => {
            let headers: Vec<String> = map.keys().cloned().collect();
            if headers.is_empty() {
                bail!("JSON object has no columns");
            }
            let columns: Result<Vec<&Vec<Value>>> = headers
                .iter()
                .map(|name| {
                    map[name]
                        .as_array()
                        .ok_or_else(|| anyhow!("Column '{name}' must be an array"))
                })
                .collect();
            let columns = columns?;
            let n_rows = columns[0].len();
            if columns.iter().any(|column| column.len() != n_rows) {
                bail!("JSON column arrays have different lengths");
            }
            let mut rows = Vec::with_capacity(n_rows);
            for row in 0..n_rows {
                let mut values = Vec::with_capacity(headers.len());
                for (col, header) in headers.iter().enumerate() {
                    values.push(json_cell(&columns[col][row], row + 1, header)?);
                }
                rows.push(values);
            }
            Ok(RawTable {
                headers,
                rows,
                source_lines: None,
            })
        }
        // Row-oriented: [{"f0": 1.0, "target": 0}, ...]
        Value::Array(items) => {
            if items.is_empty() {
                bail!("JSON array has no rows");
            }
            let mut headers: Vec<String> = Vec::new();
            for (index, item) in items.iter().enumerate() {
                let object = item
                    .as_object()
                    .ok_or_else(|| anyhow!("Row {}: expected a JSON object", index + 1))?;
                for key in object.keys() {
                    if !headers.contains(key) {
                        headers.push(key.clone());
                    }
                }
            }
            let mut rows = Vec::with_capacity(items.len());
            for (index, item) in items.iter().enumerate() {
                let object = item.as_object().expect("validated above");
                let mut values = Vec::with_capacity(headers.len());
                for header in &headers {
                    match object.get(header) {
                        Some(value) => values.push(json_cell(value, index + 1, header)?),
                        None => values.push(None),
                    }
                }
                rows.push(values);
            }
            Ok(RawTable {
                headers,
                rows,
                source_lines: None,
            })
        }
        _ => bail!("JSON data must be an array of records or an object of column arrays"),
    }
}

fn load_parquet(path: &Path) -> Result<RawTable> {
    use arrow_array::cast::AsArray;
    use arrow_array::types::{
        Float32Type, Float64Type, Int16Type, Int32Type, Int64Type, Int8Type, UInt16Type,
        UInt32Type, UInt64Type, UInt8Type,
    };
    use arrow_schema::DataType;

    let file = File::open(path).with_context(|| format!("Failed to open {}", path.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .with_context(|| format!("Invalid Parquet file {}", path.display()))?;
    let schema = builder.schema().clone();
    let headers: Vec<String> = schema.fields().iter().map(|f| f.name().clone()).collect();
    let reader = builder.build().context("Failed to build Parquet reader")?;

    let mut rows: Vec<Vec<Option<f64>>> = Vec::new();
    for batch in reader {
        let batch = batch.context("Failed to read Parquet batch")?;
        for row in 0..batch.num_rows() {
            let mut values = Vec::with_capacity(batch.num_columns());
            for (col, field) in schema.fields().iter().enumerate() {
                let array = batch.column(col);
                if array.is_null(row) {
                    values.push(None);
                    continue;
                }
                let value: Option<f64> = match field.data_type() {
                    DataType::Float64 => Some(array.as_primitive::<Float64Type>().value(row)),
                    DataType::Float32 => {
                        Some(array.as_primitive::<Float32Type>().value(row) as f64)
                    }
                    DataType::Int8 => Some(array.as_primitive::<Int8Type>().value(row) as f64),
                    DataType::Int16 => Some(array.as_primitive::<Int16Type>().value(row) as f64),
                    DataType::Int32 => Some(array.as_primitive::<Int32Type>().value(row) as f64),
                    DataType::Int64 => Some(array.as_primitive::<Int64Type>().value(row) as f64),
                    DataType::UInt8 => Some(array.as_primitive::<UInt8Type>().value(row) as f64),
                    DataType::UInt16 => Some(array.as_primitive::<UInt16Type>().value(row) as f64),
                    DataType::UInt32 => Some(array.as_primitive::<UInt32Type>().value(row) as f64),
                    DataType::UInt64 => Some(array.as_primitive::<UInt64Type>().value(row) as f64),
                    DataType::Utf8 => {
                        let text = array.as_string::<i32>().value(row);
                        parse_cell(text, row + 1, field.name())?
                    }
                    DataType::LargeUtf8 => {
                        let text = array.as_string::<i64>().value(row);
                        parse_cell(text, row + 1, field.name())?
                    }
                    other => bail!(
                        "Unsupported Parquet column type for '{}': {other}",
                        field.name()
                    ),
                };
                if let Some(number) = value {
                    if !number.is_finite() {
                        bail!(
                            "Parquet column '{}' contains a non-finite value",
                            field.name()
                        );
                    }
                }
                values.push(value);
            }
            rows.push(values);
        }
    }
    Ok(RawTable {
        headers,
        rows,
        source_lines: None,
    })
}

/// Write a numeric table (all columns as nullable Float64) to Parquet. Used by tests and dataset tooling.
pub fn write_parquet(path: &Path, headers: &[String], rows: &[Vec<Option<f64>>]) -> Result<()> {
    use arrow_array::{ArrayRef, Float64Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use std::sync::Arc;

    if headers.is_empty() {
        bail!("Cannot write an empty schema to Parquet");
    }
    let fields: Vec<Field> = headers
        .iter()
        .map(|name| Field::new(name, DataType::Float64, true))
        .collect();
    let schema = Arc::new(Schema::new(fields));
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(headers.len());
    for col in 0..headers.len() {
        let values: Vec<Option<f64>> = rows
            .iter()
            .map(|row| row.get(col).copied().flatten())
            .collect();
        columns.push(Arc::new(Float64Array::from(values)));
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let batch =
        RecordBatch::try_new(schema.clone(), columns).context("Failed to build record batch")?;
    let file =
        File::create(path).with_context(|| format!("Failed to create {}", path.display()))?;
    let mut writer =
        ArrowWriter::try_new(file, schema, None).context("Failed to create Parquet writer")?;
    writer
        .write(&batch)
        .context("Failed to write Parquet batch")?;
    writer.close().context("Failed to close Parquet writer")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_round_trip_with_missing_values() {
        let dir = tempfile::tempdir().unwrap();

        let csv_path = dir.path().join("sample.csv");
        std::fs::write(&csv_path, "f0,f1,target\n,2.5,0\n3,4,1\n").unwrap();
        let table = load_table(&csv_path, DataFormat::Csv).unwrap();
        assert_eq!(table.headers, vec!["f0", "f1", "target"]);
        assert_eq!(table.n_rows(), 2);
        assert_eq!(table.rows[0], vec![None, Some(2.5), Some(0.0)]);
        assert_eq!(table.rows[1], vec![Some(3.0), Some(4.0), Some(1.0)]);

        let json_rows = dir.path().join("rows.json");
        std::fs::write(
            &json_rows,
            r#"[{"f0":1.0,"f1":null,"target":0},{"f0":2,"f1":3.5,"target":1}]"#,
        )
        .unwrap();
        let table = load_table(&json_rows, DataFormat::Json).unwrap();
        assert_eq!(table.headers, vec!["f0", "f1", "target"]);
        assert_eq!(table.rows[0], vec![Some(1.0), None, Some(0.0)]);
        assert_eq!(table.rows[1], vec![Some(2.0), Some(3.5), Some(1.0)]);

        let json_cols = dir.path().join("cols.json");
        std::fs::write(&json_cols, r#"{"f0":[1,2],"f1":[3,null],"target":[0,1]}"#).unwrap();
        let table = load_table(&json_cols, DataFormat::Json).unwrap();
        assert_eq!(table.rows[1][1], None);
        assert_eq!(table.rows[0][0], Some(1.0));

        let parquet_path = dir.path().join("sample.parquet");
        let headers = vec!["f0".to_string(), "f1".to_string(), "target".to_string()];
        let rows = vec![
            vec![Some(1.0), None, Some(0.0)],
            vec![Some(2.0), Some(3.5), Some(1.0)],
        ];
        write_parquet(&parquet_path, &headers, &rows).unwrap();
        let table = load_table(&parquet_path, DataFormat::Parquet).unwrap();
        assert_eq!(table.headers, headers);
        assert_eq!(table.rows, rows);

        assert_eq!(
            detect_format(Path::new("a.CSV"), None).unwrap(),
            DataFormat::Csv
        );
        assert_eq!(
            detect_format(Path::new("a.bin"), Some("parquet")).unwrap(),
            DataFormat::Parquet
        );
        assert!(detect_format(Path::new("a.txt"), None).is_err());
        assert!(detect_format(Path::new("a.csv"), Some("xml")).is_err());
    }

    #[test]
    fn invalid_cells_are_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bad.csv");
        std::fs::write(&path, "f0\nnot-a-number\n").unwrap();
        let error = load_table(&path, DataFormat::Csv).unwrap_err();
        assert!(error.to_string().contains("must be numeric"), "{error}");
    }

    #[test]
    fn csv_non_finite_values_are_preserved_for_row_level_diagnostics() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("non-finite.csv");
        std::fs::write(&path, "f0,target\nNaN,0\ninf,1\n").unwrap();
        let table = load_table(&path, DataFormat::Csv).unwrap();
        assert!(table.rows[0][0].unwrap().is_nan());
        assert_eq!(table.rows[1][0], Some(f64::INFINITY));
    }

    #[test]
    fn csv_source_line_tracks_multiline_records() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("multiline.csv");
        std::fs::write(&path, "f0,target\n\"1\n\",0\n2,1\n").unwrap();
        let table = load_table(&path, DataFormat::Csv).unwrap();
        assert_eq!(table.source_lines, Some(vec![2, 4]));
    }
}

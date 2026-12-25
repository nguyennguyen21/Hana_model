//! Predict from a CSV using a saved checkpoint (scaler is loaded from the checkpoint).

use std::fs;
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use ndarray::{s, Array2, ArrayView2};
use serde::Serialize;

use crate::models::checkpoint::Checkpoint;
use crate::models::softmax_regression::argmax;
use crate::utils::round6;

#[derive(Debug, Clone, Serialize)]
pub struct Prediction {
    pub prediction: usize,
    pub probabilities: Vec<f64>,
}

/// Read feature columns `f0..f{N-1}` from a CSV; extra columns (such as `target`) are ignored.
pub fn read_features_csv(path: &Path, n_features: usize) -> Result<Array2<f64>> {
    if n_features == 0 {
        bail!("n_features must be > 0");
    }
    if !path.exists() {
        bail!("Input CSV not found: {}", path.display());
    }
    let mut reader = csv::ReaderBuilder::new()
        .has_headers(true)
        .from_path(path)
        .with_context(|| format!("Failed to open input CSV {}", path.display()))?;
    let headers = reader
        .headers()
        .context("Failed to read CSV header")?
        .clone();

    let mut feature_indices = Vec::with_capacity(n_features);
    let mut missing = Vec::new();
    for i in 0..n_features {
        let column = format!("f{i}");
        match headers.iter().position(|header| header == column.as_str()) {
            Some(index) => feature_indices.push(index),
            None => missing.push(column),
        }
    }
    if !missing.is_empty() {
        bail!("Input CSV missing feature columns: {}", missing.join(", "));
    }

    let mut rows: Vec<Vec<f64>> = Vec::new();
    for (row_index, record) in reader.records().enumerate() {
        let row_number = row_index + 2;
        let record = record.with_context(|| format!("Failed to read CSV row {row_number}"))?;
        let mut values = Vec::with_capacity(n_features);
        for &index in &feature_indices {
            let raw = record.get(index).unwrap_or("");
            let value: f64 = raw
                .parse()
                .map_err(|_| anyhow!("Row {row_number}: features must be numeric"))?;
            if !value.is_finite() {
                bail!("Row {row_number}: features contain NaN or inf");
            }
            values.push(value);
        }
        rows.push(values);
    }
    if rows.is_empty() {
        bail!("Input CSV has no data rows");
    }

    let flat: Vec<f64> = rows.into_iter().flatten().collect();
    let x = Array2::from_shape_vec((flat.len() / n_features, n_features), flat)
        .context("Failed to build feature matrix")?;
    Ok(x)
}

fn row_to_prediction(row: ndarray::ArrayView1<'_, f64>) -> Prediction {
    Prediction {
        prediction: argmax(row),
        probabilities: row.iter().map(|value| round6(*value)).collect(),
    }
}

/// Predict one sample from raw (unscaled) feature values.
pub fn predict_single(checkpoint: &Checkpoint, features: &[f64]) -> Result<Prediction> {
    let n_features = checkpoint.model.n_features();
    if features.len() != n_features {
        bail!("Expected {n_features} features, got {}", features.len());
    }
    if features.iter().any(|value| !value.is_finite()) {
        bail!("Features must be finite numbers");
    }
    let x = Array2::from_shape_vec((1, n_features), features.to_vec())
        .map_err(|error| anyhow!("Invalid feature vector: {error}"))?;
    let probs = checkpoint.predict_proba(x.view())?;
    Ok(row_to_prediction(probs.row(0)))
}

/// Parse a comma-separated feature row such as `"1.0,2.5,3.0"`.
pub fn parse_feature_row(text: &str) -> Result<Vec<f64>> {
    let mut values = Vec::new();
    for part in text.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            bail!("Empty value in feature row");
        }
        let value: f64 = trimmed
            .parse()
            .map_err(|_| anyhow!("'{trimmed}' is not a number"))?;
        if !value.is_finite() {
            bail!("Features must be finite numbers");
        }
        values.push(value);
    }
    if values.is_empty() {
        bail!("Feature row is empty");
    }
    Ok(values)
}

/// Predict in chunks of `batch_size` rows (bounded memory for large inputs).
pub fn predict_batched(
    checkpoint: &Checkpoint,
    x: ArrayView2<'_, f64>,
    batch_size: usize,
    limit: Option<usize>,
) -> Result<Vec<Prediction>> {
    if batch_size == 0 {
        bail!("batch_size must be >= 1");
    }
    let n_features = checkpoint.model.n_features();
    if x.ncols() != n_features {
        bail!("Expected 2D input with {n_features} features");
    }
    if x.nrows() == 0 {
        bail!("Input has no rows");
    }
    if x.iter().any(|value| !value.is_finite()) {
        bail!("Input contains non-finite values");
    }
    let rows = limit.unwrap_or(x.nrows()).min(x.nrows());
    let mut results = Vec::with_capacity(rows);
    let mut start = 0usize;
    while start < rows {
        let end = (start + batch_size).min(rows);
        let probs = checkpoint.predict_proba(x.slice(s![start..end, ..]))?;
        for row in probs.rows() {
            results.push(row_to_prediction(row));
        }
        start = end;
    }
    Ok(results)
}

pub fn predict(
    checkpoint: &Checkpoint,
    x: ArrayView2<'_, f64>,
    limit: Option<usize>,
) -> Result<Vec<Prediction>> {
    predict_batched(checkpoint, x, 1024, limit)
}

pub fn predict_from_csv(
    checkpoint: &Checkpoint,
    input_path: &Path,
    limit: Option<usize>,
) -> Result<Vec<Prediction>> {
    let x = read_features_csv(input_path, checkpoint.model.n_features())?;
    predict(checkpoint, x.view(), limit)
}

/// Persist predictions as JSON (`.json`) or CSV with `row,prediction,probability_*` columns.
pub fn write_predictions(path: &Path, predictions: &[Prediction]) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("Failed to create directory {}", parent.display()))?;
        }
    }
    let is_json = path
        .extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| ext.eq_ignore_ascii_case("json"))
        .unwrap_or(false);
    if is_json {
        return crate::utils::io::write_json(path, &predictions);
    }
    let n_classes = predictions
        .first()
        .map(|prediction| prediction.probabilities.len())
        .unwrap_or(0);
    let mut writer = csv::Writer::from_path(path)
        .with_context(|| format!("Failed to create {}", path.display()))?;
    let mut header = vec!["row".to_string(), "prediction".to_string()];
    for class in 0..n_classes {
        header.push(format!("probability_{class}"));
    }
    writer.write_record(&header)?;
    for (row, prediction) in predictions.iter().enumerate() {
        let mut record = vec![row.to_string(), prediction.prediction.to_string()];
        for probability in &prediction.probabilities {
            record.push(probability.to_string());
        }
        writer.write_record(&record)?;
    }
    writer.flush()?;
    Ok(())
}

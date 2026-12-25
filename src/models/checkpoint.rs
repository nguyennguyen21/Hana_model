//! Save/load a model together with its preprocessing scaler and metadata as JSON.

use std::fs;
use std::path::Path;

use anyhow::{bail, Context, Result};
use ndarray::{Array1, Array2, ArrayView2};
use serde::{Deserialize, Serialize};

use crate::models::classifier::Classifier;
use crate::models::model::Model;
use crate::models::softmax_regression::{argmax, SoftmaxRegression};
use crate::utils::io::write_json;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckpointMetadata {
    pub n_features: usize,
    pub n_classes: usize,
    pub l2: f64,
    pub seed: u64,
    pub best_epoch: usize,
    pub val_loss: f64,
    pub val_accuracy: f64,
}

#[derive(Debug, Clone)]
pub struct Checkpoint {
    pub model: Model,
    pub mean: Vec<f64>,
    pub std: Vec<f64>,
    pub metadata: CheckpointMetadata,
}

#[derive(Debug, Serialize, Deserialize)]
struct CheckpointFile {
    format_version: u32,
    model: Model,
    mean: Vec<f64>,
    std: Vec<f64>,
    metadata: CheckpointMetadata,
}

/// Format used before multiple model families were supported.
#[derive(Debug, Deserialize)]
struct LegacyCheckpointFile {
    weights: Vec<Vec<f64>>,
    bias: Vec<f64>,
    l2: f64,
    mean: Vec<f64>,
    std: Vec<f64>,
    metadata: CheckpointMetadata,
}

impl Checkpoint {
    pub fn new(
        model: impl Into<Model>,
        mean: Vec<f64>,
        std: Vec<f64>,
        metadata: CheckpointMetadata,
    ) -> Result<Self> {
        let checkpoint = Self {
            model: model.into(),
            mean,
            std,
            metadata,
        };
        checkpoint.validate()?;
        Ok(checkpoint)
    }

    pub fn model_type(&self) -> &'static str {
        self.model.kind_name()
    }

    fn validate(&self) -> Result<()> {
        self.model.validate()?;
        let n_features = self.model.n_features();
        let n_classes = self.model.n_classes();
        if self.mean.len() != n_features || self.std.len() != n_features {
            bail!("Checkpoint scaler length does not match n_features");
        }
        if self.metadata.n_features != n_features || self.metadata.n_classes != n_classes {
            bail!("Checkpoint metadata does not match model shape");
        }
        if self.mean.iter().any(|value| !value.is_finite())
            || self
                .std
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.0)
        {
            bail!("Checkpoint has invalid scaler values");
        }
        Ok(())
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        self.validate()?;
        let file = CheckpointFile {
            format_version: 2,
            model: self.model.clone(),
            mean: self.mean.clone(),
            std: self.std.clone(),
            metadata: self.metadata.clone(),
        };
        write_json(path, &file)
    }

    pub fn load(path: &Path) -> Result<Self> {
        if !path.exists() {
            bail!("Checkpoint not found: {}", path.display());
        }
        let text = fs::read_to_string(path)
            .with_context(|| format!("Failed to read checkpoint {}", path.display()))?;
        let value: serde_json::Value = serde_json::from_str(&text)
            .with_context(|| format!("Invalid checkpoint JSON: {}", path.display()))?;

        if value.get("model").is_some() {
            let file: CheckpointFile = serde_json::from_value(value)
                .with_context(|| format!("Invalid checkpoint JSON: {}", path.display()))?;
            if file.format_version != 2 {
                bail!(
                    "Unsupported checkpoint format_version {} in {}",
                    file.format_version,
                    path.display()
                );
            }
            return Self::new(file.model, file.mean, file.std, file.metadata);
        }

        // Backward compatibility with the original softmax-only checkpoint format.
        let legacy: LegacyCheckpointFile = serde_json::from_value(value)
            .with_context(|| format!("Invalid checkpoint JSON: {}", path.display()))?;
        if legacy.weights.is_empty() || legacy.weights[0].is_empty() {
            bail!("Checkpoint has empty weights: {}", path.display());
        }
        let n_features = legacy.weights.len();
        let n_classes = legacy.weights[0].len();
        if legacy.weights.iter().any(|row| row.len() != n_classes) {
            bail!("Checkpoint has ragged weights: {}", path.display());
        }
        if (legacy.metadata.l2 - legacy.l2).abs() > 1e-12 {
            bail!("Checkpoint metadata l2 does not match model l2");
        }
        let flat: Vec<f64> = legacy.weights.into_iter().flatten().collect();
        let w = Array2::from_shape_vec((n_features, n_classes), flat)
            .with_context(|| format!("Invalid checkpoint weights: {}", path.display()))?;
        let model = SoftmaxRegression {
            w,
            b: Array1::from_vec(legacy.bias),
            l2: legacy.l2,
        };
        Self::new(model, legacy.mean, legacy.std, legacy.metadata)
    }

    /// Predict class probabilities from raw (unscaled) features; scaling params come from the checkpoint.
    pub fn predict_proba(&self, raw_x: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        if raw_x.ncols() != self.mean.len() {
            bail!("Expected {} features per row", self.mean.len());
        }
        let mut scaled = Array2::zeros((raw_x.nrows(), raw_x.ncols()));
        for row in 0..raw_x.nrows() {
            for col in 0..raw_x.ncols() {
                scaled[[row, col]] = (raw_x[[row, col]] - self.mean[col]) / self.std[col];
            }
        }
        self.model.predict_proba(scaled.view())
    }

    pub fn predict(&self, raw_x: ArrayView2<'_, f64>) -> Result<Vec<usize>> {
        let probs = self.predict_proba(raw_x)?;
        Ok(probs.rows().into_iter().map(|row| argmax(row)).collect())
    }
}

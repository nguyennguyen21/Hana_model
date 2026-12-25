//! Read and validate the JSON config. Paths inside config are project-root relative.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::Deserialize;

use crate::data::quality::{MissingPolicy, OutlierPolicy};
use crate::models::model::ModelKind;
use crate::models::neural_network::Activation;
use crate::training::early_stopping::EarlyStoppingConfig;
use crate::training::scheduler::LrSchedule;

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub seed: u64,
    pub data: DataConfig,
    pub model: ModelConfig,
    pub training: TrainingConfig,
    pub output: OutputConfig,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DataConfig {
    pub n_samples: usize,
    pub n_features: usize,
    pub n_classes: usize,
    pub val_size: f64,
    pub test_size: f64,
    pub raw_path: PathBuf,
    pub processed_dir: PathBuf,
    /// Explicit input format (`csv`, `json`, `parquet`); inferred from extension when omitted.
    #[serde(default)]
    pub format: Option<String>,
    /// How to handle missing values: `error` (default), `drop`, `mean`, `median`.
    #[serde(default)]
    pub missing: MissingPolicy,
    /// How to handle outliers: `keep` (default) or `clip`.
    #[serde(default)]
    pub outliers: OutlierPolicy,
}

fn default_hidden_layers() -> Vec<usize> {
    vec![16]
}
fn default_max_depth() -> usize {
    8
}
fn default_min_samples_split() -> usize {
    2
}
fn default_min_samples_leaf() -> usize {
    1
}
fn default_n_estimators() -> usize {
    10
}
fn default_k() -> usize {
    5
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelConfig {
    /// Model family: `softmax_regression` (default), `logistic_regression`, `decision_tree`,
    /// `random_forest`, `knn`, `svm`, `neural_network`.
    #[serde(default)]
    pub kind: ModelKind,
    #[serde(default)]
    pub l2: f64,
    /// Hidden layer widths for `neural_network`.
    #[serde(default = "default_hidden_layers")]
    pub hidden_layers: Vec<usize>,
    /// Hidden activation for `neural_network`: `relu` or `tanh`.
    #[serde(default)]
    pub activation: Activation,
    /// Maximum tree depth for `decision_tree` / `random_forest`.
    #[serde(default = "default_max_depth")]
    pub max_depth: usize,
    #[serde(default = "default_min_samples_split")]
    pub min_samples_split: usize,
    #[serde(default = "default_min_samples_leaf")]
    pub min_samples_leaf: usize,
    /// Number of trees for `random_forest`.
    #[serde(default = "default_n_estimators")]
    pub n_estimators: usize,
    /// Features considered per split for trees; `None` = all for a tree, sqrt(p) for a forest.
    #[serde(default)]
    pub max_features: Option<usize>,
    /// Neighbours for `knn`.
    #[serde(default = "default_k")]
    pub k: usize,
    /// Inverse-distance weighting for `knn`.
    #[serde(default)]
    pub distance_weighted: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainingConfig {
    pub epochs: usize,
    pub learning_rate: f64,
    pub batch_size: usize,
    /// Optional early stopping on validation loss.
    #[serde(default)]
    pub early_stopping: Option<EarlyStoppingConfig>,
    /// Optional learning-rate schedule; default is a constant learning rate.
    #[serde(default)]
    pub lr_schedule: Option<LrSchedule>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutputConfig {
    pub checkpoint: PathBuf,
    pub train_metrics: PathBuf,
}

impl Config {
    pub fn validate(&self) -> Result<()> {
        if self.data.n_samples == 0 {
            bail!("data.n_samples must be > 0");
        }
        if self.data.n_features == 0 {
            bail!("data.n_features must be > 0");
        }
        if self.data.n_classes < 2 {
            bail!("data.n_classes must be >= 2");
        }
        let (val, test) = (self.data.val_size, self.data.test_size);
        if !(val > 0.0 && val < 1.0 && test > 0.0 && test < 1.0 && val + test < 1.0) {
            bail!("data.val_size and data.test_size must be in (0, 1) and sum to < 1");
        }
        if !self.model.l2.is_finite() || self.model.l2 < 0.0 {
            bail!("model.l2 must be finite and >= 0");
        }
        if self.model.hidden_layers.iter().any(|&size| size == 0) {
            bail!("model.hidden_layers sizes must be >= 1");
        }
        if self.model.max_depth == 0 {
            bail!("model.max_depth must be >= 1");
        }
        if self.model.min_samples_split == 0 || self.model.min_samples_leaf == 0 {
            bail!("model.min_samples_split and model.min_samples_leaf must be >= 1");
        }
        if self.model.n_estimators == 0 {
            bail!("model.n_estimators must be >= 1");
        }
        if self.model.k == 0 {
            bail!("model.k must be >= 1");
        }
        if self.training.epochs == 0 {
            bail!("training.epochs must be > 0");
        }
        if !self.training.learning_rate.is_finite() || self.training.learning_rate <= 0.0 {
            bail!("training.learning_rate must be finite and > 0");
        }
        if self.training.batch_size == 0 {
            bail!("training.batch_size must be > 0");
        }
        if let Some(schedule) = &self.training.lr_schedule {
            schedule.validate()?;
        }
        if let Some(early) = &self.training.early_stopping {
            early.validate()?;
        }
        if self.output.checkpoint.as_os_str().is_empty() {
            bail!("output.checkpoint must be a non-empty path");
        }
        if self.output.train_metrics.as_os_str().is_empty() {
            bail!("output.train_metrics must be a non-empty path");
        }
        Ok(())
    }
}

/// Return `(config, project_root)`. A config is expected at `<project_root>/configs/<name>.json`.
pub fn resolve_config(path: &Path) -> Result<(Config, PathBuf)> {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .context("Failed to read current directory")?
            .join(path)
    };
    let text = fs::read_to_string(&absolute)
        .with_context(|| format!("Failed to read config {}", absolute.display()))?;
    let cfg: Config = serde_json::from_str(&text)
        .with_context(|| format!("Invalid config {}", absolute.display()))?;
    cfg.validate()?;
    let root = absolute
        .parent()
        .and_then(Path::parent)
        .context("Config must live in <project_root>/configs/<name>.json")?
        .to_path_buf();
    Ok((cfg, root))
}

pub fn resolve_path(root: &Path, path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        root.join(path)
    }
}

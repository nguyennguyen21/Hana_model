//! Hyperparameter tuning: exhaustive grid search scored on the validation split.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::config::Config;
use crate::data::dataset::{load_split, DatasetSplit};
use crate::models::checkpoint::Checkpoint;
use crate::training::train::train_on_split;
use crate::utils::io::{read_json, write_json};
use crate::utils::round6;

/// JSON grid file: `{ "param_grid": { "kind": ["knn", "softmax_regression"], "k": [3, 5] } }`.
#[derive(Debug, Clone, Deserialize)]
pub struct TuningGrid {
    pub param_grid: BTreeMap<String, Vec<serde_json::Value>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TrialResult {
    pub rank: usize,
    pub params: BTreeMap<String, serde_json::Value>,
    pub val_loss: f64,
    pub val_accuracy: f64,
    pub best_epoch: usize,
    pub epochs_run: usize,
    pub model_type: String,
    pub failed: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TuningReport {
    pub n_trials: usize,
    pub n_failed: usize,
    pub best: Option<TrialResult>,
    pub trials: Vec<TrialResult>,
}

/// Apply one `key = value` override to a config clone.
pub fn apply_override(cfg: &mut Config, key: &str, value: &serde_json::Value) -> Result<()> {
    let number = |value: &serde_json::Value, name: &str| -> Result<f64> {
        value
            .as_f64()
            .ok_or_else(|| anyhow::anyhow!("Value for '{name}' must be a number"))
    };
    let string = |value: &serde_json::Value, name: &str| -> Result<String> {
        value
            .as_str()
            .map(|text| text.to_string())
            .ok_or_else(|| anyhow::anyhow!("Value for '{name}' must be a string"))
    };
    match key {
        "kind" | "model.kind" => {
            cfg.model.kind = string(value, key)?.parse()?;
        }
        "l2" | "model.l2" => cfg.model.l2 = number(value, key)?,
        "hidden_layers" | "model.hidden_layers" => {
            let sizes: Vec<usize> = value
                .as_array()
                .ok_or_else(|| anyhow::anyhow!("hidden_layers must be an array of integers"))?
                .iter()
                .map(|item| {
                    item.as_u64()
                        .map(|v| v as usize)
                        .ok_or_else(|| anyhow::anyhow!("hidden_layers must contain integers"))
                })
                .collect::<Result<_>>()?;
            cfg.model.hidden_layers = sizes;
        }
        "activation" | "model.activation" => {
            let text = string(value, key)?;
            cfg.model.activation = match text.as_str() {
                "relu" => crate::models::neural_network::Activation::Relu,
                "tanh" => crate::models::neural_network::Activation::Tanh,
                other => bail!("Unknown activation '{other}' (expected relu or tanh)"),
            };
        }
        "max_depth" | "model.max_depth" => {
            cfg.model.max_depth = number(value, key)?.max(0.0) as usize;
        }
        "min_samples_split" | "model.min_samples_split" => {
            cfg.model.min_samples_split = number(value, key)?.max(0.0) as usize;
        }
        "min_samples_leaf" | "model.min_samples_leaf" => {
            cfg.model.min_samples_leaf = number(value, key)?.max(0.0) as usize;
        }
        "n_estimators" | "model.n_estimators" => {
            cfg.model.n_estimators = number(value, key)?.max(0.0) as usize;
        }
        "max_features" | "model.max_features" => {
            cfg.model.max_features = if value.is_null() {
                None
            } else {
                Some(number(value, key)?.max(1.0) as usize)
            };
        }
        "k" | "model.k" => cfg.model.k = number(value, key)?.max(0.0) as usize,
        "distance_weighted" | "model.distance_weighted" => {
            cfg.model.distance_weighted = value
                .as_bool()
                .ok_or_else(|| anyhow::anyhow!("distance_weighted must be a boolean"))?;
        }
        "epochs" | "training.epochs" => cfg.training.epochs = number(value, key)?.max(0.0) as usize,
        "learning_rate" | "training.learning_rate" => {
            cfg.training.learning_rate = number(value, key)?
        }
        "batch_size" | "training.batch_size" => {
            cfg.training.batch_size = number(value, key)?.max(0.0) as usize;
        }
        other => bail!("Unknown tuning parameter '{other}'"),
    }
    Ok(())
}

fn cartesian_product(
    grid: &BTreeMap<String, Vec<serde_json::Value>>,
) -> Vec<Vec<(String, serde_json::Value)>> {
    let mut combos: Vec<Vec<(String, serde_json::Value)>> = vec![Vec::new()];
    for (key, values) in grid {
        let mut next = Vec::new();
        for combo in &combos {
            for value in values {
                let mut extended = combo.clone();
                extended.push((key.clone(), value.clone()));
                next.push(extended);
            }
        }
        combos = next;
    }
    combos
}

/// Run grid search over the processed train/val splits. Optionally saves the best checkpoint.
pub fn run_tuning(
    base_cfg: &Config,
    root: &Path,
    grid: &TuningGrid,
    out_path: &Path,
    best_checkpoint_path: Option<&Path>,
) -> Result<TuningReport> {
    if grid.param_grid.is_empty() {
        bail!("param_grid must not be empty");
    }
    if grid.param_grid.values().any(|values| values.is_empty()) {
        bail!("param_grid values must not be empty");
    }
    let processed_dir = crate::config::resolve_path(root, &base_cfg.data.processed_dir);
    let train: DatasetSplit = load_split(&processed_dir.join("train.json"))?;
    let val: DatasetSplit = load_split(&processed_dir.join("val.json"))?;
    let scaler = crate::data::dataset::load_scaler(&processed_dir)?;
    let dataset_version =
        crate::data::versioning::load_manifest(&processed_dir)?.map(|manifest| manifest.version);

    let combos = cartesian_product(&grid.param_grid);
    let mut trials: Vec<TrialResult> = Vec::with_capacity(combos.len());
    let mut best_config: Option<Config> = None;

    for combo in combos {
        let mut cfg = base_cfg.clone();
        let mut params = BTreeMap::new();
        let mut override_error: Option<String> = None;
        for (key, value) in &combo {
            params.insert(key.clone(), value.clone());
            if let Err(error) = apply_override(&mut cfg, key, value) {
                override_error = Some(format!("{error:#}"));
                break;
            }
        }
        let outcome = match override_error {
            Some(message) => Err(anyhow::anyhow!(message)),
            None => match cfg.validate() {
                Ok(()) => train_on_split(&cfg, &train, &val),
                Err(error) => Err(error),
            },
        };
        match outcome {
            Ok(trained) => {
                if best_config.is_none()
                    || trained.metadata.val_loss
                        < trials
                            .iter()
                            .filter_map(|t| t.failed.is_none().then_some(t.val_loss))
                            .fold(f64::INFINITY, f64::min)
                {
                    best_config = Some(cfg);
                }
                trials.push(TrialResult {
                    rank: 0,
                    params,
                    val_loss: trained.metadata.val_loss,
                    val_accuracy: trained.metadata.val_accuracy,
                    best_epoch: trained.metadata.best_epoch,
                    epochs_run: trained.epochs_run,
                    model_type: trained.model.kind_name().to_string(),
                    failed: None,
                });
            }
            Err(error) => {
                trials.push(TrialResult {
                    rank: 0,
                    params,
                    val_loss: f64::INFINITY,
                    val_accuracy: 0.0,
                    best_epoch: 0,
                    epochs_run: 0,
                    model_type: cfg.model.kind.as_str().to_string(),
                    failed: Some(format!("{error:#}")),
                });
            }
        }
    }

    let mut successful: Vec<usize> = trials
        .iter()
        .enumerate()
        .filter_map(|(index, trial)| trial.failed.is_none().then_some(index))
        .collect();
    successful.sort_by(|&a, &b| {
        trials[a]
            .val_loss
            .partial_cmp(&trials[b].val_loss)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                trials[b]
                    .val_accuracy
                    .partial_cmp(&trials[a].val_accuracy)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });
    for (rank, &index) in successful.iter().enumerate() {
        trials[index].rank = rank + 1;
    }

    let best = successful.first().map(|&index| trials[index].clone());
    if let (Some(cfg), Some(path)) = (&best_config, best_checkpoint_path) {
        let trained = train_on_split(cfg, &train, &val)?;
        let checkpoint = Checkpoint::new(trained.model, scaler.mean, scaler.std, trained.metadata)?;
        checkpoint.save(path)?;
    }

    let report = TuningReport {
        n_trials: trials.len(),
        n_failed: trials.iter().filter(|trial| trial.failed.is_some()).count(),
        best,
        trials,
    };
    write_json(out_path, &report)?;
    let _ = dataset_version;
    Ok(report)
}

pub fn load_grid(path: &Path) -> Result<TuningGrid> {
    read_json(path).with_context(|| format!("Invalid tuning grid {}", path.display()))
}

/// Summary helper used by CLI and dashboards.
pub fn tuning_output_path(root: &Path) -> PathBuf {
    root.join("reports").join("metrics").join("tuning.json")
}

#[allow(dead_code)]
fn round(value: f64) -> f64 {
    round6(value)
}

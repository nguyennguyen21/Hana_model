//! Compare several checkpoints on the same processed split.

use std::path::{Path, PathBuf};

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

use crate::data::dataset::load_split;
use crate::evaluation::evaluate::{evaluate_model, macro_f1};
use crate::models::checkpoint::Checkpoint;
use crate::utils::io::write_json;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComparisonRow {
    pub rank: usize,
    pub checkpoint: String,
    pub model_type: String,
    pub accuracy: f64,
    pub loss: f64,
    pub macro_f1: f64,
    pub roc_auc_macro: Option<f64>,
    pub pr_auc_macro: Option<f64>,
    pub n_samples: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComparisonReport {
    pub split: String,
    pub n_samples: usize,
    pub results: Vec<ComparisonRow>,
}

/// Evaluate each checkpoint on `split_path`, keeping only the classification metrics needed
/// for model selection. Results are ranked by accuracy (desc), then loss (asc).
pub fn compare_checkpoints(
    checkpoint_paths: &[PathBuf],
    split_path: &Path,
    out_path: Option<&Path>,
) -> Result<ComparisonReport> {
    if checkpoint_paths.is_empty() {
        bail!("At least one checkpoint is required for comparison");
    }
    let split = load_split(split_path)?;
    let mut rows = Vec::with_capacity(checkpoint_paths.len());
    for checkpoint_path in checkpoint_paths {
        let checkpoint = Checkpoint::load(checkpoint_path)?;
        let report = evaluate_model(&checkpoint.model, split.x.view(), &split.y)?;
        rows.push(ComparisonRow {
            rank: 0,
            checkpoint: checkpoint_path.display().to_string(),
            model_type: checkpoint.model_type().to_string(),
            accuracy: report.accuracy,
            loss: report.loss,
            macro_f1: crate::utils::round6(macro_f1(&report.per_class)),
            roc_auc_macro: report.roc_auc_macro,
            pr_auc_macro: report.pr_auc_macro,
            n_samples: report.n_samples,
        });
    }
    rows.sort_by(|a, b| {
        b.accuracy
            .partial_cmp(&a.accuracy)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                a.loss
                    .partial_cmp(&b.loss)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });
    for (index, row) in rows.iter_mut().enumerate() {
        row.rank = index + 1;
    }
    let comparison = ComparisonReport {
        split: split_path.display().to_string(),
        n_samples: split.len(),
        results: rows,
    };
    if let Some(out_path) = out_path {
        write_json(out_path, &comparison)?;
    }
    Ok(comparison)
}

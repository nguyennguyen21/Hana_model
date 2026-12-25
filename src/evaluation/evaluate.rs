//! Evaluate a saved checkpoint on a processed split and write a metrics report.
//!
//! Includes accuracy, loss, per-class precision/recall/F1, confusion matrix and one-vs-rest
//! ROC-AUC / PR-AUC computed from the predicted probabilities.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{bail, Result};
use ndarray::ArrayView2;
use serde::{Deserialize, Serialize};

use crate::data::dataset::load_split;
use crate::models::checkpoint::Checkpoint;
use crate::models::classifier::Classifier;
use crate::utils::io::write_json;
use crate::utils::round6;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassMetrics {
    pub precision: f64,
    pub recall: f64,
    pub f1: f64,
    pub support: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClassAuc {
    #[serde(default)]
    pub roc_auc: Option<f64>,
    #[serde(default)]
    pub pr_auc: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvaluationReport {
    pub n_samples: usize,
    pub loss: f64,
    pub accuracy: f64,
    pub confusion_matrix: Vec<Vec<usize>>,
    pub per_class: BTreeMap<String, ClassMetrics>,
    #[serde(default)]
    pub roc_auc_macro: Option<f64>,
    #[serde(default)]
    pub pr_auc_macro: Option<f64>,
    #[serde(default)]
    pub per_class_auc: BTreeMap<String, ClassAuc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split: Option<String>,
}

/// ROC-AUC for binary labels using the rank (Mann-Whitney U) formula.
/// Returns `None` when only one class is present in `y_true`.
pub fn roc_auc_score(y_true: &[bool], scores: &[f64]) -> Option<f64> {
    if y_true.len() != scores.len() || y_true.is_empty() {
        return None;
    }
    let n_pos = y_true.iter().filter(|&&label| label).count();
    let n_neg = y_true.len() - n_pos;
    if n_pos == 0 || n_neg == 0 {
        return None;
    }
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| {
        scores[a]
            .partial_cmp(&scores[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut rank_sum_pos = 0.0;
    let mut i = 0;
    while i < order.len() {
        let mut j = i + 1;
        while j < order.len() && scores[order[j]] == scores[order[i]] {
            j += 1;
        }
        // 1-based average rank for the tie group [i, j).
        let average_rank = ((i + 1) + j) as f64 / 2.0;
        for &index in &order[i..j] {
            if y_true[index] {
                rank_sum_pos += average_rank;
            }
        }
        i = j;
    }
    let u = rank_sum_pos - (n_pos * (n_pos + 1)) as f64 / 2.0;
    Some(u / (n_pos * n_neg) as f64)
}

/// Average precision (area under the precision-recall curve) for binary labels.
/// Returns `None` when there are no positive labels.
pub fn average_precision_score(y_true: &[bool], scores: &[f64]) -> Option<f64> {
    if y_true.len() != scores.len() || y_true.is_empty() {
        return None;
    }
    let positives = y_true.iter().filter(|&&label| label).count();
    if positives == 0 {
        return None;
    }
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut tp = 0usize;
    let mut fp = 0usize;
    let mut previous_recall = 0.0;
    let mut average_precision = 0.0;
    let mut i = 0;
    while i < order.len() {
        let mut j = i;
        // Process a whole tie group together so equal scores are not ordered arbitrarily.
        while j < order.len() && scores[order[j]] == scores[order[i]] {
            if y_true[order[j]] {
                tp += 1;
            } else {
                fp += 1;
            }
            j += 1;
        }
        let precision = tp as f64 / (tp + fp).max(1) as f64;
        let recall = tp as f64 / positives as f64;
        average_precision += (recall - previous_recall) * precision;
        previous_recall = recall;
        i = j;
    }
    Some(average_precision)
}

pub fn macro_f1(per_class: &BTreeMap<String, ClassMetrics>) -> f64 {
    if per_class.is_empty() {
        return 0.0;
    }
    per_class.values().map(|metrics| metrics.f1).sum::<f64>() / per_class.len() as f64
}

pub fn evaluate_model<M: Classifier + ?Sized>(
    model: &M,
    x: ArrayView2<'_, f64>,
    y: &[usize],
) -> Result<EvaluationReport> {
    if x.nrows() != y.len() || y.is_empty() {
        bail!("X and y must be non-empty with one label per row");
    }
    let n_classes = model.n_classes();
    if y.iter().any(|&label| label >= n_classes) {
        bail!("Labels must be in [0, {n_classes})");
    }

    let probs = model.predict_proba(x)?;
    let predictions: Vec<usize> = probs
        .rows()
        .into_iter()
        .map(crate::models::softmax_regression::argmax)
        .collect();
    let mut confusion = vec![vec![0usize; n_classes]; n_classes];
    for (&target, &prediction) in y.iter().zip(predictions.iter()) {
        confusion[target][prediction] += 1;
    }

    let mut per_class = BTreeMap::new();
    for cls in 0..n_classes {
        let tp = confusion[cls][cls];
        let fp: usize = confusion.iter().map(|row| row[cls]).sum::<usize>() - tp;
        let fn_count: usize = confusion[cls].iter().sum::<usize>() - tp;
        let precision = if tp + fp > 0 {
            tp as f64 / (tp + fp) as f64
        } else {
            0.0
        };
        let recall = if tp + fn_count > 0 {
            tp as f64 / (tp + fn_count) as f64
        } else {
            0.0
        };
        let f1 = if precision + recall > 0.0 {
            2.0 * precision * recall / (precision + recall)
        } else {
            0.0
        };
        let support: usize = confusion[cls].iter().sum();
        per_class.insert(
            cls.to_string(),
            ClassMetrics {
                precision: round6(precision),
                recall: round6(recall),
                f1: round6(f1),
                support,
            },
        );
    }

    let mut per_class_auc = BTreeMap::new();
    let mut roc_values = Vec::new();
    let mut pr_values = Vec::new();
    for cls in 0..n_classes {
        let binary_labels: Vec<bool> = y.iter().map(|&label| label == cls).collect();
        let scores: Vec<f64> = (0..y.len()).map(|row| probs[[row, cls]]).collect();
        let roc = roc_auc_score(&binary_labels, &scores).map(round6);
        let pr = average_precision_score(&binary_labels, &scores).map(round6);
        if let Some(value) = roc {
            roc_values.push(value);
        }
        if let Some(value) = pr {
            pr_values.push(value);
        }
        per_class_auc.insert(
            cls.to_string(),
            ClassAuc {
                roc_auc: roc,
                pr_auc: pr,
            },
        );
    }
    let roc_auc_macro = if roc_values.is_empty() {
        None
    } else {
        Some(round6(
            roc_values.iter().sum::<f64>() / roc_values.len() as f64,
        ))
    };
    let pr_auc_macro = if pr_values.is_empty() {
        None
    } else {
        Some(round6(
            pr_values.iter().sum::<f64>() / pr_values.len() as f64,
        ))
    };

    let accuracy = y
        .iter()
        .zip(predictions.iter())
        .filter(|(a, b)| a == b)
        .count() as f64
        / y.len() as f64;
    Ok(EvaluationReport {
        n_samples: y.len(),
        loss: round6(model.loss(x, y)?),
        accuracy: round6(accuracy),
        confusion_matrix: confusion,
        per_class,
        roc_auc_macro,
        pr_auc_macro,
        per_class_auc,
        model_type: None,
        checkpoint: None,
        split: None,
    })
}

pub fn run_evaluate(
    checkpoint_path: &Path,
    split_path: &Path,
    out_path: &Path,
) -> Result<EvaluationReport> {
    let checkpoint = Checkpoint::load(checkpoint_path)?;
    let split = load_split(split_path)?;
    let mut report = evaluate_model(&checkpoint.model, split.x.view(), &split.y)?;
    report.model_type = Some(checkpoint.model_type().to_string());
    report.checkpoint = Some(checkpoint_path.display().to_string());
    report.split = Some(split_path.display().to_string());
    write_json(out_path, &report)?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auc_metrics_match_perfect_and_partial_rankings() {
        let y = [true, true, false, false];
        let perfect = [0.9, 0.8, 0.2, 0.1];
        assert!((roc_auc_score(&y, &perfect).unwrap() - 1.0).abs() < 1e-12);
        assert!((average_precision_score(&y, &perfect).unwrap() - 1.0).abs() < 1e-12);

        let reversed = [0.1, 0.2, 0.8, 0.9];
        assert!((roc_auc_score(&y, &reversed).unwrap() - 0.0).abs() < 1e-12);

        // All tied scores -> ROC-AUC 0.5.
        let tied = [0.5, 0.5, 0.5, 0.5];
        assert!((roc_auc_score(&y, &tied).unwrap() - 0.5).abs() < 1e-12);
        // With precision 0.5 at every recall step, AP = 0.5.
        assert!((average_precision_score(&y, &tied).unwrap() - 0.5).abs() < 1e-12);

        let partial = [0.9, 0.3, 0.8, 0.1];
        let auc = roc_auc_score(&y, &partial).unwrap();
        assert!(auc > 0.5 && auc < 1.0, "auc {auc}");
        assert!(average_precision_score(&y, &partial).unwrap() > 0.5);

        assert!(roc_auc_score(&[true, true], &[0.5, 0.6]).is_none());
        assert!(average_precision_score(&[false, false], &[0.5, 0.6]).is_none());
    }
}

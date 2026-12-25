//! Stratified k-fold cross-validation with per-fold preprocessing (no scaler leakage).

use std::path::Path;

use anyhow::{bail, Result};
use ndarray::Array2;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};

use crate::config::{resolve_path, Config};
use crate::data::dataset::{DatasetSplit, StandardScaler};
use crate::data::formats::{detect_format, load_table};
use crate::data::quality::{clean_table, project_required, table_to_xy};
use crate::evaluation::evaluate::{evaluate_model, macro_f1};
use crate::training::train::train_on_split;
use crate::utils::io::write_json;
use crate::utils::round6;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FoldResult {
    pub fold: usize,
    pub n_train: usize,
    pub n_val: usize,
    pub accuracy: f64,
    pub loss: f64,
    pub macro_f1: f64,
    pub roc_auc_macro: Option<f64>,
    pub pr_auc_macro: Option<f64>,
    pub best_epoch: usize,
    pub epochs_run: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrossValidationReport {
    pub model_type: String,
    pub k: usize,
    pub seed: u64,
    pub accuracy_mean: f64,
    pub accuracy_std: f64,
    pub loss_mean: f64,
    pub roc_auc_mean: Option<f64>,
    pub pr_auc_mean: Option<f64>,
    pub folds: Vec<FoldResult>,
}

/// Assign each row to one of `k` folds, stratified by class.
pub fn stratified_k_fold_indices(
    y: &[usize],
    k: usize,
    seed: u64,
) -> Result<Vec<(Vec<usize>, Vec<usize>)>> {
    if k < 2 {
        bail!("k must be >= 2 for cross-validation");
    }
    if y.len() < k {
        bail!(
            "Need at least k={k} samples for cross-validation, got {}",
            y.len()
        );
    }
    let mut classes: Vec<usize> = y
        .iter()
        .copied()
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    if classes.len() < 2 {
        bail!("Dataset must contain at least 2 classes");
    }
    let mut rng = StdRng::seed_from_u64(seed);
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); k];
    for class in classes.drain(..) {
        let mut indices: Vec<usize> = y
            .iter()
            .enumerate()
            .filter_map(|(index, &label)| (label == class).then_some(index))
            .collect();
        if indices.len() < k {
            bail!(
                "Class {class} has only {} samples, cannot fill {k} stratified folds",
                indices.len()
            );
        }
        indices.shuffle(&mut rng);
        for (position, index) in indices.into_iter().enumerate() {
            buckets[position % k].push(index);
        }
    }
    let mut folds = Vec::with_capacity(k);
    for (fold, test_indices) in buckets.into_iter().enumerate() {
        let test_set: std::collections::BTreeSet<usize> = test_indices.iter().copied().collect();
        let mut train_indices: Vec<usize> = (0..y.len())
            .filter(|index| !test_set.contains(index))
            .collect();
        // Rotate the training order per fold so training shuffles are independent.
        let shift = (fold * 104_729) % train_indices.len().max(1);
        train_indices.rotate_left(shift);
        folds.push((train_indices, test_indices));
    }
    Ok(folds)
}

fn subset_rows(x: &Array2<f64>, indices: &[usize]) -> Array2<f64> {
    let mut out = Array2::zeros((indices.len(), x.ncols()));
    for (new_row, &old_row) in indices.iter().enumerate() {
        for col in 0..x.ncols() {
            out[[new_row, col]] = x[[old_row, col]];
        }
    }
    out
}

fn inner_train_val_indices(y: &[usize], val_fraction: f64, seed: u64) -> (Vec<usize>, Vec<usize>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let classes: std::collections::BTreeSet<usize> = y.iter().copied().collect();
    let mut train = Vec::new();
    let mut val = Vec::new();
    for class in classes {
        let mut indices: Vec<usize> = y
            .iter()
            .enumerate()
            .filter_map(|(index, &label)| (label == class).then_some(index))
            .collect();
        indices.shuffle(&mut rng);
        let n_val = if indices.len() <= 1 {
            0
        } else {
            ((indices.len() as f64 * val_fraction).round() as usize).clamp(1, indices.len() - 1)
        };
        val.extend_from_slice(&indices[..n_val]);
        train.extend_from_slice(&indices[n_val..]);
    }
    (train, val)
}

fn mean_of(values: &[f64]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f64>() / values.len() as f64
    }
}

fn sample_std(values: &[f64], mean: f64) -> f64 {
    if values.len() < 2 {
        return 0.0;
    }
    let variance = values
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / (values.len() - 1) as f64;
    variance.sqrt()
}

/// Run stratified k-fold cross-validation on raw (unscaled) data.
pub fn cross_validate(
    cfg: &Config,
    raw_x: &Array2<f64>,
    raw_y: &[usize],
    k: usize,
) -> Result<CrossValidationReport> {
    if raw_x.nrows() != raw_y.len() {
        bail!("X and y must have one label per row");
    }
    let folds = stratified_k_fold_indices(raw_y, k, cfg.seed)?;
    let mut results = Vec::with_capacity(k);

    for (fold_index, (train_idx, test_idx)) in folds.into_iter().enumerate() {
        let fold_train_x = subset_rows(raw_x, &train_idx);
        let fold_train_y: Vec<usize> = train_idx.iter().map(|&i| raw_y[i]).collect();
        let fold_test_x = subset_rows(raw_x, &test_idx);
        let fold_test_y: Vec<usize> = test_idx.iter().map(|&i| raw_y[i]).collect();

        let (inner_train_idx, inner_val_idx) = inner_train_val_indices(
            &fold_train_y,
            0.15,
            cfg.seed.wrapping_add(fold_index as u64 * 31 + 1),
        );
        let inner_train_x = subset_rows(&fold_train_x, &inner_train_idx);
        let inner_train_y: Vec<usize> = inner_train_idx.iter().map(|&i| fold_train_y[i]).collect();
        let inner_val_x = subset_rows(&fold_train_x, &inner_val_idx);
        let inner_val_y: Vec<usize> = inner_val_idx.iter().map(|&i| fold_train_y[i]).collect();

        let scaler = StandardScaler::fit(inner_train_x.view())?;
        let train_split = DatasetSplit {
            x: scaler.transform(inner_train_x.view())?,
            y: inner_train_y,
        };
        let val_split = DatasetSplit {
            x: scaler.transform(inner_val_x.view())?,
            y: inner_val_y,
        };
        let test_split = DatasetSplit {
            x: scaler.transform(fold_test_x.view())?,
            y: fold_test_y,
        };

        let trained = train_on_split(cfg, &train_split, &val_split)?;
        let report = evaluate_model(&trained.model, test_split.x.view(), &test_split.y)?;
        results.push(FoldResult {
            fold: fold_index + 1,
            n_train: train_split.len(),
            n_val: test_split.len(),
            accuracy: report.accuracy,
            loss: report.loss,
            macro_f1: round6(macro_f1(&report.per_class)),
            roc_auc_macro: report.roc_auc_macro,
            pr_auc_macro: report.pr_auc_macro,
            best_epoch: trained.metadata.best_epoch,
            epochs_run: trained.epochs_run,
        });
    }

    let accuracies: Vec<f64> = results.iter().map(|fold| fold.accuracy).collect();
    let accuracy_mean = mean_of(&accuracies);
    let roc_values: Vec<f64> = results
        .iter()
        .filter_map(|fold| fold.roc_auc_macro)
        .collect();
    let pr_values: Vec<f64> = results
        .iter()
        .filter_map(|fold| fold.pr_auc_macro)
        .collect();

    Ok(CrossValidationReport {
        model_type: cfg.model.kind.as_str().to_string(),
        k,
        seed: cfg.seed,
        accuracy_mean: round6(accuracy_mean),
        accuracy_std: round6(sample_std(&accuracies, accuracy_mean)),
        loss_mean: round6(mean_of(
            &results.iter().map(|fold| fold.loss).collect::<Vec<_>>(),
        )),
        roc_auc_mean: if roc_values.is_empty() {
            None
        } else {
            Some(round6(mean_of(&roc_values)))
        },
        pr_auc_mean: if pr_values.is_empty() {
            None
        } else {
            Some(round6(mean_of(&pr_values)))
        },
        folds: results,
    })
}

/// Load raw data from config (applying missing/outlier policies) and run k-fold CV.
pub fn run_cross_validation(
    cfg: &Config,
    root: &Path,
    k: usize,
    out_path: Option<&Path>,
) -> Result<CrossValidationReport> {
    let raw_path = resolve_path(root, &cfg.data.raw_path);
    let format = detect_format(&raw_path, cfg.data.format.as_deref())?;
    let loaded = load_table(&raw_path, format)?;
    let mut table = project_required(&loaded, cfg.data.n_features)?;
    clean_table(
        &mut table,
        cfg.data.n_features,
        cfg.data.missing,
        cfg.data.outliers,
    )?;
    let (rows, y) = table_to_xy(&table, cfg.data.n_features, cfg.data.n_classes)?;
    let flat: Vec<f64> = rows.into_iter().flatten().collect();
    let x = Array2::from_shape_vec((y.len(), cfg.data.n_features), flat)
        .map_err(|error| anyhow::anyhow!("Failed to build feature matrix: {error}"))?;
    let report = cross_validate(cfg, &x, &y, k)?;
    if let Some(path) = out_path {
        write_json(path, &report)?;
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folds_are_stratified_and_disjoint() {
        let y: Vec<usize> = (0..30).map(|i| i % 3).collect();
        let folds = stratified_k_fold_indices(&y, 5, 42).unwrap();
        assert_eq!(folds.len(), 5);
        let mut seen_test = Vec::new();
        for (train, test) in &folds {
            assert_eq!(test.len(), 6);
            assert_eq!(train.len(), 24);
            for class in 0..3 {
                let in_test = test.iter().filter(|&&i| y[i] == class).count();
                assert_eq!(in_test, 2);
            }
            let train_set: std::collections::BTreeSet<usize> = train.iter().copied().collect();
            assert!(test.iter().all(|index| !train_set.contains(index)));
            seen_test.extend(test.iter().copied());
        }
        seen_test.sort_unstable();
        assert_eq!(seen_test, (0..30).collect::<Vec<_>>());
        assert!(stratified_k_fold_indices(&y, 1, 0).is_err());
        let tiny = [0usize, 1, 1];
        assert!(stratified_k_fold_indices(&tiny, 3, 0).is_err());
    }
}

//! Validate raw data, split train/val/test (stratified), scale using train statistics only.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Result};
use ndarray::{Array2, ArrayView2};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde::Serialize;

use crate::config::{resolve_path, Config};
use crate::data::dataset::{save_split, DatasetSplit, StandardScaler};
use crate::data::formats::{detect_format, load_table, DataFormat};
use crate::data::quality::{
    analyze_table, clean_table, project_required, table_to_xy, QualityReport,
};
use crate::data::versioning::{
    compute_version_id, file_sha256, save_manifest, unix_timestamp, DatasetManifest,
};
use crate::utils::io::write_json;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct SplitCounts {
    pub train: usize,
    pub val: usize,
    pub test: usize,
}

#[derive(Debug)]
pub struct PreparedData {
    pub counts: SplitCounts,
    pub processed_dir: PathBuf,
    pub version: String,
    pub manifest: DatasetManifest,
    pub quality: QualityReport,
}

/// Load a raw CSV and reject missing columns, missing/non-numeric/NaN values and invalid labels.
pub fn load_raw_csv(
    path: &Path,
    n_features: usize,
    n_classes: usize,
) -> Result<(Array2<f64>, Vec<usize>)> {
    if n_features == 0 {
        bail!("n_features must be > 0");
    }
    if !path.exists() {
        bail!(
            "Raw data not found: {}. Run `cargo run --release -- make-dataset` first.",
            path.display()
        );
    }
    let table = load_table(path, DataFormat::Csv)?;
    let table = project_required(&table, n_features)?;
    let (rows, y) = table_to_xy(&table, n_features, n_classes)?;
    let flat: Vec<f64> = rows.into_iter().flatten().collect();
    let x = Array2::from_shape_vec((y.len(), n_features), flat)
        .map_err(|error| anyhow!("Failed to build feature matrix: {error}"))?;
    Ok((x, y))
}

/// Return (train, val, test) splits, stratified by class.
pub fn split_dataset(
    x: ArrayView2<'_, f64>,
    y: &[usize],
    val_size: f64,
    test_size: f64,
    seed: u64,
) -> Result<(DatasetSplit, DatasetSplit, DatasetSplit)> {
    if x.nrows() != y.len() {
        bail!("X must have one label per row");
    }
    if !(val_size > 0.0
        && val_size < 1.0
        && test_size > 0.0
        && test_size < 1.0
        && val_size + test_size < 1.0)
    {
        bail!("val_size and test_size must be in (0, 1) and sum to < 1");
    }
    let classes: BTreeSet<usize> = y.iter().copied().collect();
    if classes.len() < 2 {
        bail!("Dataset must contain at least 2 classes");
    }

    let mut rng = StdRng::seed_from_u64(seed);
    let mut train_idx = Vec::new();
    let mut val_idx = Vec::new();
    let mut test_idx = Vec::new();

    for class in classes {
        let mut indices: Vec<usize> = y
            .iter()
            .enumerate()
            .filter_map(|(index, &label)| (label == class).then_some(index))
            .collect();
        indices.shuffle(&mut rng);
        let n_test = (indices.len() as f64 * test_size).round() as usize;
        let n_val = (indices.len() as f64 * val_size).round() as usize;
        if indices.len() < n_test + n_val + 1 {
            bail!(
                "Class {class} has too few samples ({}) for this split",
                indices.len()
            );
        }
        test_idx.extend_from_slice(&indices[..n_test]);
        val_idx.extend_from_slice(&indices[n_test..n_test + n_val]);
        train_idx.extend_from_slice(&indices[n_test + n_val..]);
    }

    train_idx.shuffle(&mut rng);
    val_idx.shuffle(&mut rng);
    test_idx.shuffle(&mut rng);

    let make_split = |indices: &[usize]| -> DatasetSplit {
        let mut split_x = Array2::zeros((indices.len(), x.ncols()));
        let mut split_y = Vec::with_capacity(indices.len());
        for (new_row, &old_row) in indices.iter().enumerate() {
            for col in 0..x.ncols() {
                split_x[[new_row, col]] = x[[old_row, col]];
            }
            split_y.push(y[old_row]);
        }
        DatasetSplit {
            x: split_x,
            y: split_y,
        }
    };

    Ok((
        make_split(&train_idx),
        make_split(&val_idx),
        make_split(&test_idx),
    ))
}

pub fn prepare_data(cfg: &Config, root: &Path) -> Result<PreparedData> {
    let raw_path = resolve_path(root, &cfg.data.raw_path);
    let processed_dir = resolve_path(root, &cfg.data.processed_dir);
    let format = detect_format(&raw_path, cfg.data.format.as_deref())?;
    let raw_hash = file_sha256(&raw_path)?;

    let loaded = load_table(&raw_path, format)?;
    let mut table = project_required(&loaded, cfg.data.n_features)?;
    let n_rows_raw = table.n_rows();

    // Quality report describes the raw input before any cleaning.
    let quality = analyze_table(&table, cfg.data.n_features, cfg.data.n_classes)?;
    write_json(&processed_dir.join("quality_report.json"), &quality)?;

    let (dropped_missing_rows, clipped_values) = clean_table(
        &mut table,
        cfg.data.n_features,
        cfg.data.missing,
        cfg.data.outliers,
    )?;
    let (rows, y) = table_to_xy(&table, cfg.data.n_features, cfg.data.n_classes)?;
    let n_rows_used = rows.len();
    let flat: Vec<f64> = rows.into_iter().flatten().collect();
    let x = Array2::from_shape_vec((n_rows_used, cfg.data.n_features), flat)
        .map_err(|error| anyhow!("Failed to build feature matrix: {error}"))?;

    let (train, val, test) = split_dataset(
        x.view(),
        &y,
        cfg.data.val_size,
        cfg.data.test_size,
        cfg.seed,
    )?;
    let scaler = StandardScaler::fit(train.x.view())?;
    let counts = SplitCounts {
        train: train.len(),
        val: val.len(),
        test: test.len(),
    };

    let train_x = scaler.transform(train.x.view())?;
    let val_x = scaler.transform(val.x.view())?;
    let test_x = scaler.transform(test.x.view())?;

    save_split(
        &processed_dir.join("train.json"),
        &DatasetSplit {
            x: train_x,
            y: train.y,
        },
        &scaler,
    )?;
    save_split(
        &processed_dir.join("val.json"),
        &DatasetSplit { x: val_x, y: val.y },
        &scaler,
    )?;
    save_split(
        &processed_dir.join("test.json"),
        &DatasetSplit {
            x: test_x,
            y: test.y,
        },
        &scaler,
    )?;

    let version = compute_version_id(
        &raw_hash,
        cfg.data.n_features,
        cfg.data.n_classes,
        cfg.seed,
        cfg.data.val_size,
        cfg.data.test_size,
    );
    let manifest = DatasetManifest {
        version: version.clone(),
        created_at: unix_timestamp(),
        raw_file: cfg.data.raw_path.display().to_string(),
        raw_sha256: raw_hash,
        format,
        n_features: cfg.data.n_features,
        n_classes: cfg.data.n_classes,
        seed: cfg.seed,
        val_size: cfg.data.val_size,
        test_size: cfg.data.test_size,
        n_rows_raw,
        n_rows_used,
        dropped_missing_rows,
        clipped_values,
        train: counts.train,
        val: counts.val,
        test: counts.test,
        features: (0..cfg.data.n_features).map(|i| format!("f{i}")).collect(),
    };
    save_manifest(&processed_dir, &manifest, &scaler)?;

    Ok(PreparedData {
        counts,
        processed_dir,
        version,
        manifest,
        quality,
    })
}

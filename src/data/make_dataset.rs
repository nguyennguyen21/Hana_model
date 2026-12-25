//! Create a synthetic raw dataset so the whole pipeline can run from zero.
//!
//! Replace this generator with your real download/ingest step; keep the raw CSV schema
//! (f0..fN, target) or adapt the loader in preprocess.rs to your real columns.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use ndarray::Array2;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::config::{resolve_path, Config};
use crate::utils::sample_standard_normal;

pub fn generate_blobs(
    n_samples: usize,
    n_features: usize,
    n_classes: usize,
    seed: u64,
) -> Result<(Array2<f64>, Vec<usize>)> {
    if n_samples == 0 || n_features == 0 || n_classes < 2 {
        bail!("Need n_samples > 0, n_features > 0 and n_classes >= 2");
    }
    let mut rng = StdRng::seed_from_u64(seed);

    let mut centers = Array2::zeros((n_classes, n_features));
    for value in centers.iter_mut() {
        *value = sample_standard_normal(&mut rng) * 3.0;
    }

    let mut x = Array2::zeros((n_samples, n_features));
    let mut y = Vec::with_capacity(n_samples);
    for row in 0..n_samples {
        let label = rng.gen_range(0..n_classes);
        y.push(label);
        for col in 0..n_features {
            x[[row, col]] = centers[[label, col]] + sample_standard_normal(&mut rng) * 0.6;
        }
    }
    Ok((x, y))
}

pub fn write_raw_csv(path: &Path, x: &Array2<f64>, y: &[usize]) -> Result<()> {
    if x.nrows() != y.len() {
        bail!("x must have the same number of rows as y");
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("Failed to create directory {}", parent.display()))?;
        }
    }
    let mut writer = csv::Writer::from_path(path)
        .with_context(|| format!("Failed to open {} for writing", path.display()))?;
    let mut header: Vec<String> = (0..x.ncols()).map(|i| format!("f{i}")).collect();
    header.push("target".to_string());
    writer.write_record(&header)?;
    for (row, &label) in x.rows().into_iter().zip(y.iter()) {
        let mut record: Vec<String> = row.iter().map(|value| format!("{value:.6}")).collect();
        record.push(label.to_string());
        writer.write_record(&record)?;
    }
    writer.flush()?;
    Ok(())
}

/// Generate the configured synthetic dataset and save it to `data.raw_path`.
pub fn make_dataset(cfg: &Config, root: &Path) -> Result<PathBuf> {
    let (x, y) = generate_blobs(
        cfg.data.n_samples,
        cfg.data.n_features,
        cfg.data.n_classes,
        cfg.seed,
    )?;
    let raw_path = resolve_path(root, &cfg.data.raw_path);
    write_raw_csv(&raw_path, &x, &y)?;
    Ok(raw_path)
}

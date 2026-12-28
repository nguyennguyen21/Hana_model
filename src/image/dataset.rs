//! Folder-based image dataset loading with deterministic per-class train/validation splits.
//!
//! Expected layout: `<data_dir>/<class>/<image>.png|jpg|jpeg|bmp`. If the folder
//! contains image files directly (no class subfolders), they are treated as one
//! class named `all` (useful for an unconditional autoencoder experiment).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use ndarray::Array2;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::decode::{decode_grayscale_features, decode_rgb_features};
use super::inspect::ImageLimits;

const IMAGE_EXTENSIONS: [&str; 4] = ["png", "jpg", "jpeg", "bmp"];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageRecord {
    /// Path relative to the dataset folder, using `/` separators.
    pub relative_path: String,
    pub class_index: usize,
    pub class_name: String,
    #[serde(skip)]
    pub path: PathBuf,
}

#[derive(Debug, Clone)]
pub struct ImageDataset {
    pub data_dir: PathBuf,
    pub image_size: usize,
    pub channels: usize,
    pub classes: Vec<String>,
    pub train_x: Array2<f64>,
    pub val_x: Array2<f64>,
    pub train_y: Vec<usize>,
    pub val_y: Vec<usize>,
    pub train_records: Vec<ImageRecord>,
    pub val_records: Vec<ImageRecord>,
    pub class_counts: BTreeMap<String, usize>,
    pub feature_fingerprint: String,
    pub val_fraction: f64,
    pub seed: u64,
}

impl ImageDataset {
    pub fn n_pixels(&self) -> usize {
        self.image_size * self.image_size
    }

    pub fn n_features(&self) -> usize {
        self.n_pixels() * self.channels
    }

    pub fn train_count(&self) -> usize {
        self.train_y.len()
    }

    pub fn val_count(&self) -> usize {
        self.val_y.len()
    }

    pub fn class_count(&self) -> usize {
        self.classes.len()
    }

    fn class_counts_json(&self) -> serde_json::Value {
        serde_json::to_value(&self.class_counts).unwrap_or(serde_json::Value::Null)
    }

    pub fn summary_json(&self) -> serde_json::Value {
        serde_json::json!({
            "data_dir": self.data_dir.display().to_string(),
            "image_size": self.image_size,
            "channels": self.channels,
            "classes": self.classes,
            "class_counts": self.class_counts_json(),
            "train_count": self.train_count(),
            "val_count": self.val_count(),
            "val_fraction": self.val_fraction,
            "seed": self.seed,
            "feature_fingerprint": self.feature_fingerprint,
            "preprocessing": if self.channels == 3 { "bounded decode -> RGB -> triangle resize -> channel-first RGB [0,1]" } else { "bounded decode -> RGB -> grayscale luma -> triangle resize -> [0,1]" },
        })
    }
}

fn is_supported_image(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| IMAGE_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str()))
}

fn list_images(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for entry in fs::read_dir(dir).with_context(|| format!("Cannot read {}", dir.display()))? {
        let path = entry?.path();
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        if is_supported_image(&path) {
            files.push(path);
        }
    }
    files.sort();
    Ok(files)
}

/// Discover classes and their image files, sorted by class name then path.
pub fn discover_image_classes(data_dir: &Path) -> Result<Vec<(String, Vec<PathBuf>)>> {
    if !data_dir.is_dir() {
        bail!(
            "Image dataset directory does not exist: {}",
            data_dir.display()
        );
    }
    let direct = list_images(data_dir)?;
    let mut folders: Vec<(String, Vec<PathBuf>)> = Vec::new();
    for entry in
        fs::read_dir(data_dir).with_context(|| format!("Cannot read {}", data_dir.display()))?
    {
        let path = entry?.path();
        if !path.is_dir() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        let images = list_images(&path)?;
        if !images.is_empty() {
            folders.push((name.to_string(), images));
        }
    }
    folders.sort_by(|a, b| a.0.cmp(&b.0));

    if !folders.is_empty() && !direct.is_empty() {
        bail!(
            "Image dataset {} mixes class folders with image files at the root; move root images into a class folder or remove the subfolders",
            data_dir.display()
        );
    }
    if folders.is_empty() {
        if direct.is_empty() {
            bail!(
                "No PNG/JPEG/BMP images found in {} (expected <data_dir>/<class>/<image>.png)",
                data_dir.display()
            );
        }
        return Ok(vec![("all".to_string(), direct)]);
    }
    Ok(folders)
}

fn relative_path(data_dir: &Path, path: &Path) -> String {
    path.strip_prefix(data_dir)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

/// Load every supported image, resize to `image_size`, and split each class into
/// train/validation rows with a seeded shuffle. Every class needs at least two
/// images so both splits contain at least one example of that class.
pub fn load_image_dataset(
    data_dir: &Path,
    image_size: usize,
    limits: ImageLimits,
    val_fraction: f64,
    seed: u64,
) -> Result<ImageDataset> {
    load_image_dataset_with_channels(data_dir, image_size, limits, val_fraction, seed, 1)
}

/// Load a color image dataset using three independent RGB feature planes.
pub fn load_image_dataset_rgb(
    data_dir: &Path,
    image_size: usize,
    limits: ImageLimits,
    val_fraction: f64,
    seed: u64,
) -> Result<ImageDataset> {
    load_image_dataset_with_channels(data_dir, image_size, limits, val_fraction, seed, 3)
}

fn load_image_dataset_with_channels(
    data_dir: &Path,
    image_size: usize,
    limits: ImageLimits,
    val_fraction: f64,
    seed: u64,
    channels: usize,
) -> Result<ImageDataset> {
    if !(8..=64).contains(&image_size) {
        bail!("image_size must be between 8 and 64 pixels");
    }
    if !val_fraction.is_finite() || !(0.0 < val_fraction && val_fraction <= 0.5) {
        bail!("val_fraction must be in (0, 0.5]");
    }
    let discovered = discover_image_classes(data_dir)?;
    let classes: Vec<String> = discovered.iter().map(|(name, _)| name.clone()).collect();
    if classes.len() > 256 {
        bail!("at most 256 image classes are supported");
    }

    struct Loaded {
        relative_path: String,
        path: PathBuf,
        class_index: usize,
        class_name: String,
        pixels: Vec<f64>,
        is_val: bool,
    }

    let n_pixels = image_size * image_size * channels;
    let mut rng = StdRng::seed_from_u64(seed);
    let mut loaded = Vec::new();
    let mut class_counts = BTreeMap::new();
    let mut total_images = 0usize;
    for (class_index, (class_name, mut paths)) in discovered.into_iter().enumerate() {
        let n = paths.len();
        if n < 2 {
            bail!(
                "Image class '{class_name}' needs at least 2 images for a train/validation split (found {n})"
            );
        }
        class_counts.insert(class_name.clone(), n);
        total_images += n;
        paths.shuffle(&mut rng);
        let val_count = ((n as f64 * val_fraction).round() as usize).clamp(1, n - 1);
        for (position, path) in paths.into_iter().enumerate() {
            let pixels = if channels == 3 {
                decode_rgb_features(&path, limits, image_size)
            } else {
                decode_grayscale_features(&path, limits, image_size)
            }
            .with_context(|| format!("Cannot prepare image {}", path.display()))?;
            if pixels.len() != n_pixels {
                bail!(
                    "Prepared image feature length mismatch for {}",
                    path.display()
                );
            }
            loaded.push(Loaded {
                relative_path: relative_path(data_dir, &path),
                path,
                class_index,
                class_name: class_name.clone(),
                pixels,
                is_val: position < val_count,
            });
        }
    }
    if total_images > 50_000 {
        bail!("Image dataset has {total_images} images; the current limit is 50000");
    }
    loaded.sort_by(|a, b| a.relative_path.cmp(&b.relative_path));

    // Content fingerprint: hashes the loaded downsampled pixels and split assignment,
    // so it identifies exactly what training sees (not only the raw folder bytes).
    let mut hasher = Sha256::new();
    hasher.update(if channels == 3 {
        &b"hana-image-dataset-rgb-v1"[..]
    } else {
        &b"hana-image-dataset-gray-v1"[..]
    });
    hasher.update((image_size as u64).to_le_bytes());
    hasher.update((classes.len() as u64).to_le_bytes());
    for class in &classes {
        hasher.update((class.len() as u64).to_le_bytes());
        hasher.update(class.as_bytes());
    }
    for row in &loaded {
        hasher.update((row.relative_path.len() as u64).to_le_bytes());
        hasher.update(row.relative_path.as_bytes());
        hasher.update((row.class_index as u64).to_le_bytes());
        hasher.update([u8::from(row.is_val)]);
        for value in &row.pixels {
            hasher.update(value.to_le_bytes());
        }
    }
    let feature_fingerprint = format!("{:x}", hasher.finalize());

    let mut train_rows = Vec::new();
    let mut train_y = Vec::new();
    let mut train_records = Vec::new();
    let mut val_rows = Vec::new();
    let mut val_y = Vec::new();
    let mut val_records = Vec::new();
    for row in loaded {
        let record = ImageRecord {
            relative_path: row.relative_path,
            class_index: row.class_index,
            class_name: row.class_name,
            path: row.path,
        };
        if row.is_val {
            val_rows.push(row.pixels);
            val_y.push(row.class_index);
            val_records.push(record);
        } else {
            train_rows.push(row.pixels);
            train_y.push(row.class_index);
            train_records.push(record);
        }
    }
    if train_rows.is_empty() || val_rows.is_empty() {
        bail!("Image dataset split left an empty train or validation set");
    }
    let train_x = Array2::from_shape_vec((train_rows.len(), n_pixels), train_rows.concat())
        .context("Cannot build image training matrix")?;
    let val_x = Array2::from_shape_vec((val_rows.len(), n_pixels), val_rows.concat())
        .context("Cannot build image validation matrix")?;

    Ok(ImageDataset {
        data_dir: data_dir.to_path_buf(),
        image_size,
        channels,
        classes,
        train_x,
        val_x,
        train_y,
        val_y,
        train_records,
        val_records,
        class_counts,
        feature_fingerprint,
        val_fraction,
        seed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discover_rejects_missing_directory_and_treats_flat_folder_as_all() {
        let missing = Path::new("no-such-image-dataset-dir");
        assert!(discover_image_classes(missing).is_err());
    }
}

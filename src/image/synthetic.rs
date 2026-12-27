//! Deterministic synthetic shape images for smoke tests and the first image lab runs.
//!
//! These are generated pixel by pixel as real PNG files. They are only a
//! stand-in dataset: training on them does not say anything about real photos.

use std::fs;
use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::data::versioning::unix_timestamp;
use crate::utils::io::write_json;

pub const SYNTHETIC_CLASSES: [&str; 3] = ["circle", "square", "cross"];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyntheticImageConfig {
    pub out_dir: PathBuf,
    #[serde(default = "default_synthetic_classes")]
    pub classes: Vec<String>,
    pub per_class: usize,
    pub image_size: usize,
    pub seed: u64,
}

fn default_synthetic_classes() -> Vec<String> {
    SYNTHETIC_CLASSES
        .iter()
        .map(|name| name.to_string())
        .collect()
}

impl Default for SyntheticImageConfig {
    fn default() -> Self {
        Self {
            out_dir: PathBuf::from("data/raw/images/shapes"),
            classes: default_synthetic_classes(),
            per_class: 24,
            image_size: 32,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SyntheticImageEntry {
    pub class: String,
    pub index: usize,
    /// Path relative to the dataset directory, using `/` separators.
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyntheticImageManifest {
    pub format_version: u32,
    pub kind: String,
    pub classes: Vec<String>,
    pub per_class: usize,
    pub total_images: usize,
    pub image_size: usize,
    pub seed: u64,
    pub created_at: u64,
    pub items: Vec<SyntheticImageEntry>,
    pub note: String,
}

fn validate_class(name: &str) -> Result<()> {
    let valid = !name.is_empty()
        && name.len() <= 32
        && name
            .chars()
            .all(|ch| ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == '_' || ch == '-');
    if !valid {
        bail!("synthetic image class names must match [a-z0-9_-]{{1,32}}");
    }
    if !SYNTHETIC_CLASSES.contains(&name) {
        bail!(
            "unsupported synthetic image class '{name}' (supported: {})",
            SYNTHETIC_CLASSES.join(", ")
        );
    }
    Ok(())
}

/// Render one grayscale shape into RGB pixels with mild deterministic noise.
fn render_shape(class: &str, size: usize, rng: &mut StdRng) -> Vec<u8> {
    let s = size as f64;
    let cx: f64 = (s - 1.0) / 2.0 + rng.gen_range(-0.08_f64..0.08) * s;
    let cy: f64 = (s - 1.0) / 2.0 + rng.gen_range(-0.08_f64..0.08) * s;
    let radius: f64 = rng.gen_range(0.28_f64..0.38) * s;
    let half_w: f64 = rng.gen_range(0.22_f64..0.31) * s;
    let half_h: f64 = rng.gen_range(0.22_f64..0.31) * s;
    let arm: f64 = rng.gen_range(0.33_f64..0.42) * s;
    let thickness: f64 = rng.gen_range(0.065_f64..0.10) * s;
    let foreground: f64 = rng.gen_range(218.0_f64..246.0);
    let background: f64 = rng.gen_range(18.0_f64..38.0);
    let tilt: f64 = rng.gen_range(-1.0_f64..1.0) * 0.12;
    let (sin_t, cos_t) = tilt.sin_cos();

    let mut pixels = Vec::with_capacity(size * size * 3);
    for y in 0..size {
        for x in 0..size {
            let dx = x as f64 - cx;
            let dy = y as f64 - cy;
            let inside = match class {
                "circle" => dx * dx + dy * dy <= radius * radius,
                "square" => dx.abs() <= half_w && dy.abs() <= half_h,
                "cross" => {
                    let rx = dx * cos_t - dy * sin_t;
                    let ry = dx * sin_t + dy * cos_t;
                    (rx.abs() <= arm && ry.abs() <= thickness)
                        || (ry.abs() <= arm && rx.abs() <= thickness)
                }
                _ => false,
            };
            let base: f64 = if inside { foreground } else { background };
            let noise: f64 = rng.gen_range(-12.0_f64..12.0);
            let value: f64 = (base + noise).clamp(0.0, 255.0).round();
            pixels.extend_from_slice(&[value as u8, value as u8, value as u8]);
        }
    }
    pixels
}

/// Write synthetic shape PNGs under `<out_dir>/<class>/<index>.png` plus a manifest.
pub fn generate_synthetic_images(config: &SyntheticImageConfig) -> Result<SyntheticImageManifest> {
    if config.classes.is_empty() {
        bail!("at least one synthetic image class is required");
    }
    if config.per_class == 0 || config.per_class > 2000 {
        bail!("per_class must be between 1 and 2000");
    }
    if config.classes.len() > 8 {
        bail!("at most 8 synthetic image classes are supported");
    }
    if !(16..=64).contains(&config.image_size) {
        bail!("synthetic image_size must be between 16 and 64 pixels");
    }
    let mut seen = std::collections::BTreeSet::new();
    for class in &config.classes {
        validate_class(class)?;
        if !seen.insert(class.as_str()) {
            bail!("duplicate synthetic image class '{class}'");
        }
    }

    fs::create_dir_all(&config.out_dir)
        .with_context(|| format!("Cannot create {}", config.out_dir.display()))?;
    let mut rng = StdRng::seed_from_u64(config.seed);
    let mut items = Vec::with_capacity(config.classes.len() * config.per_class);
    for class in &config.classes {
        let class_dir = config.out_dir.join(class);
        fs::create_dir_all(&class_dir)
            .with_context(|| format!("Cannot create {}", class_dir.display()))?;
        for index in 0..config.per_class {
            let pixels = render_shape(class, config.image_size, &mut rng);
            let image = image::RgbImage::from_raw(
                config.image_size as u32,
                config.image_size as u32,
                pixels,
            )
            .context("Synthetic image buffer size mismatch")?;
            let file_name = format!("{index:04}.png");
            let path = class_dir.join(&file_name);
            image
                .save(&path)
                .with_context(|| format!("Cannot write synthetic image {}", path.display()))?;
            let bytes =
                fs::read(&path).with_context(|| format!("Cannot read back {}", path.display()))?;
            let sha256 = format!("{:x}", Sha256::digest(&bytes));
            items.push(SyntheticImageEntry {
                class: class.clone(),
                index,
                path: format!("{class}/{file_name}"),
                sha256,
                bytes: bytes.len() as u64,
            });
        }
    }

    let manifest = SyntheticImageManifest {
        format_version: 1,
        kind: "synthetic_image_shapes".to_string(),
        classes: config.classes.clone(),
        per_class: config.per_class,
        total_images: items.len(),
        image_size: config.image_size,
        seed: config.seed,
        created_at: unix_timestamp(),
        items,
        note: "Procedural grayscale shape PNGs for pipeline validation; not a real-world image dataset."
            .to_string(),
    };
    write_json(&config.out_dir.join("manifest.json"), &manifest)?;
    Ok(manifest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_bad_synthetic_configs() {
        let mut config = SyntheticImageConfig::default();
        config.per_class = 0;
        assert!(generate_synthetic_images(&config).is_err());
        let mut config = SyntheticImageConfig::default();
        config.classes = vec!["not_a_shape".into()];
        assert!(generate_synthetic_images(&config).is_err());
        let mut config = SyntheticImageConfig::default();
        config.image_size = 500;
        assert!(generate_synthetic_images(&config).is_err());
    }
}

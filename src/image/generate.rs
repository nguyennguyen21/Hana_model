//! Sampling, PNG export and generation manifests for the from-scratch image VAE.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use rand::rngs::StdRng;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::data::versioning::unix_timestamp;
use crate::utils::io::write_json;
use crate::utils::{round6, sample_standard_normal};

use super::vae::VaeCheckpoint;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VaeGenerateConfig {
    pub output_dir: PathBuf,
    #[serde(default = "default_samples_per_class")]
    pub samples_per_class: usize,
    #[serde(default = "default_scale")]
    pub scale: u32,
    #[serde(default = "default_seed")]
    pub seed: u64,
    /// Optional subset of class names; `None` means every class in the checkpoint.
    #[serde(default)]
    pub classes: Option<Vec<String>>,
}

fn default_samples_per_class() -> usize {
    2
}
fn default_scale() -> u32 {
    4
}
fn default_seed() -> u64 {
    42
}

impl Default for VaeGenerateConfig {
    fn default() -> Self {
        Self {
            output_dir: PathBuf::from("reports/images/generated"),
            samples_per_class: default_samples_per_class(),
            scale: default_scale(),
            seed: default_seed(),
            classes: None,
        }
    }
}

impl VaeGenerateConfig {
    pub fn validate(&self) -> Result<()> {
        if self.samples_per_class == 0 || self.samples_per_class > 64 {
            bail!("samples_per_class must be between 1 and 64");
        }
        if self.scale == 0 || self.scale > 8 {
            bail!("scale must be between 1 and 8");
        }
        if let Some(classes) = &self.classes {
            if classes.is_empty() {
                bail!("classes filter, when provided, must not be empty");
            }
            let mut seen = std::collections::BTreeSet::new();
            for class in classes {
                if class.trim().is_empty() {
                    bail!("class filter names must not be empty");
                }
                if !seen.insert(class.as_str()) {
                    bail!("duplicate class filter '{class}'");
                }
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeneratedImageFile {
    pub class: String,
    pub class_index: usize,
    pub sample_index: usize,
    /// File name inside the generation output directory.
    pub file: String,
    pub width: u32,
    pub height: u32,
    pub native_width: u32,
    pub native_height: u32,
    pub mean_intensity: f64,
    pub bytes: u64,
    pub sha256: String,
    pub latent_seed: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationManifest {
    pub format_version: u32,
    pub kind: String,
    pub model_type: String,
    pub model: String,
    pub classes: Vec<String>,
    pub samples_per_class: usize,
    pub latent_dim: usize,
    pub native_size: usize,
    pub scale: u32,
    pub width: u32,
    pub height: u32,
    pub seed: u64,
    pub created_at: u64,
    pub output_dir: String,
    pub items: Vec<GeneratedImageFile>,
    pub note: String,
}

fn mix_seed(seed: u64, class_index: usize, sample_index: usize) -> u64 {
    let mut value = seed
        ^ (class_index as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (sample_index as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

fn sanitize_filename(value: &str) -> String {
    let cleaned: String = value
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
                ch
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = cleaned.trim_matches('_');
    if trimmed.is_empty() {
        "class".to_string()
    } else {
        trimmed.chars().take(32).collect()
    }
}

pub struct SavedPng {
    pub width: u32,
    pub height: u32,
    pub bytes: u64,
    pub sha256: String,
    pub mean_intensity: f64,
}

/// Save one normalized grayscale pixel field as an RGB PNG, optionally upscaled
/// with nearest-neighbor blocks for easier viewing.
pub fn save_grayscale_png(
    path: &Path,
    pixels: &[f64],
    size: usize,
    scale: u32,
) -> Result<SavedPng> {
    if !(8..=64).contains(&size) {
        bail!("image size must be between 8 and 64 pixels");
    }
    if pixels.len() != size * size {
        bail!("expected {} pixels, got {}", size * size, pixels.len());
    }
    if scale == 0 || scale > 8 {
        bail!("scale must be between 1 and 8");
    }
    if pixels
        .iter()
        .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
    {
        bail!("pixel values must be finite and within [0, 1]");
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("Cannot create {}", parent.display()))?;
        }
    }
    let width = size * scale as usize;
    let height = size * scale as usize;
    let mut image = image::RgbImage::new(width as u32, height as u32);
    let mut sum = 0.0f64;
    for (index, value) in pixels.iter().enumerate() {
        let x = index % size;
        let y = index / size;
        let gray = (value.clamp(0.0, 1.0) * 255.0).round() as u8;
        sum += f64::from(gray) / 255.0;
        for dy in 0..scale {
            for dx in 0..scale {
                image.put_pixel(
                    (x * scale as usize + dx as usize) as u32,
                    (y * scale as usize + dy as usize) as u32,
                    image::Rgb([gray, gray, gray]),
                );
            }
        }
    }
    image
        .save(path)
        .with_context(|| format!("Cannot save generated PNG {}", path.display()))?;
    let bytes = fs::read(path).with_context(|| format!("Cannot read back {}", path.display()))?;
    Ok(SavedPng {
        width: width as u32,
        height: height as u32,
        bytes: bytes.len() as u64,
        sha256: format!("{:x}", Sha256::digest(&bytes)),
        mean_intensity: if pixels.is_empty() {
            0.0
        } else {
            sum / pixels.len() as f64
        },
    })
}

/// Sample the VAE prior for each selected class, decode to pixels, write PNGs
/// and a `manifest.json` describing every generated file.
pub fn generate_images(
    checkpoint: &VaeCheckpoint,
    model_path: &Path,
    config: &VaeGenerateConfig,
) -> Result<GenerationManifest> {
    checkpoint.validate()?;
    config.validate()?;
    let selected: Vec<usize> = match &config.classes {
        None => (0..checkpoint.model.n_classes()).collect(),
        Some(requested) => {
            let mut indices = Vec::with_capacity(requested.len());
            for name in requested {
                let Some(index) = checkpoint
                    .model
                    .classes
                    .iter()
                    .position(|class| class == name)
                else {
                    bail!(
                        "Unknown generation class '{name}'; checkpoint classes: {}",
                        checkpoint.model.classes.join(", ")
                    );
                };
                indices.push(index);
            }
            indices
        }
    };
    fs::create_dir_all(&config.output_dir)
        .with_context(|| format!("Cannot create {}", config.output_dir.display()))?;

    let mut items = Vec::new();
    let size = checkpoint.model.image_size;
    for &class_index in &selected {
        let class = &checkpoint.model.classes[class_index];
        for sample_index in 0..config.samples_per_class {
            let latent_seed = mix_seed(config.seed, class_index, sample_index);
            let mut rng = StdRng::seed_from_u64(latent_seed);
            let latent: Vec<f64> = (0..checkpoint.model.latent_dim)
                .map(|_| sample_standard_normal(&mut rng))
                .collect();
            let pixels = checkpoint.model.decode(&latent, class_index)?;
            let file = format!(
                "c{class_index:02}_{}_s{sample_index:03}.png",
                sanitize_filename(class)
            );
            let saved =
                save_grayscale_png(&config.output_dir.join(&file), &pixels, size, config.scale)?;
            items.push(GeneratedImageFile {
                class: class.clone(),
                class_index,
                sample_index,
                file,
                width: saved.width,
                height: saved.height,
                native_width: size as u32,
                native_height: size as u32,
                mean_intensity: round6(saved.mean_intensity),
                bytes: saved.bytes,
                sha256: saved.sha256,
                latent_seed,
            });
        }
    }
    let side = (size * config.scale as usize) as u32;
    let manifest = GenerationManifest {
        format_version: 1,
        kind: "image_vae_samples".to_string(),
        model_type: checkpoint.model_type.clone(),
        model: model_path.display().to_string(),
        classes: selected
            .iter()
            .map(|&index| checkpoint.model.classes[index].clone())
            .collect(),
        samples_per_class: config.samples_per_class,
        latent_dim: checkpoint.model.latent_dim,
        native_size: size,
        scale: config.scale,
        width: side,
        height: side,
        seed: config.seed,
        created_at: unix_timestamp(),
        output_dir: config.output_dir.display().to_string(),
        items,
        note: "Samples are drawn from N(0, I) and decoded by a tiny from-scratch class-conditional VAE. Pixel art is low-resolution grayscale; review quality before official use.".to_string(),
    };
    write_json(&config.output_dir.join("manifest.json"), &manifest)?;
    Ok(manifest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_writer_rejects_bad_pixels_and_scale() {
        let dir = tempfile::tempdir().unwrap();
        assert!(save_grayscale_png(&dir.path().join("a.png"), &[0.5; 63], 8, 1).is_err());
        assert!(save_grayscale_png(&dir.path().join("a.png"), &[0.5; 64], 8, 0).is_err());
        assert!(save_grayscale_png(&dir.path().join("a.png"), &[1.5; 64], 8, 1).is_err());
    }

    #[test]
    fn png_writer_creates_upscaled_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested").join("out.png");
        let saved = save_grayscale_png(&path, &[0.5; 64], 8, 4).unwrap();
        assert_eq!((saved.width, saved.height), (32, 32));
        assert!(path.is_file());
        assert_eq!(saved.sha256.len(), 64);
    }
}

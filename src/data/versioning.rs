//! Dataset versioning: content-addressed manifests written next to the processed splits.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::data::dataset::StandardScaler;
use crate::data::formats::DataFormat;
use crate::utils::io::{read_json, write_json};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DatasetManifest {
    pub version: String,
    pub created_at: u64,
    pub raw_file: String,
    pub raw_sha256: String,
    pub format: DataFormat,
    pub n_features: usize,
    pub n_classes: usize,
    pub seed: u64,
    pub val_size: f64,
    pub test_size: f64,
    pub n_rows_raw: usize,
    pub n_rows_used: usize,
    pub dropped_missing_rows: usize,
    pub clipped_values: usize,
    pub train: usize,
    pub val: usize,
    pub test: usize,
    pub features: Vec<String>,
}

pub fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

pub fn chunk_id(prefix: &str, text: &str) -> String {
    sha256_hex(format!("{prefix}:{text}").as_bytes())
}

pub fn file_sha256(path: &Path) -> Result<String> {
    let bytes = fs::read(path).with_context(|| format!("Failed to read {}", path.display()))?;
    Ok(sha256_hex(&bytes))
}

/// Deterministic version id: identical data + config produces the same version.
pub fn compute_version_id(
    raw_sha256: &str,
    n_features: usize,
    n_classes: usize,
    seed: u64,
    val_size: f64,
    test_size: f64,
) -> String {
    let text = format!("{raw_sha256}:{n_features}:{n_classes}:{seed}:{val_size}:{test_size}");
    sha256_hex(text.as_bytes())[..16].to_string()
}

pub fn manifest_path(processed_dir: &Path) -> PathBuf {
    processed_dir.join("manifest.json")
}

pub fn versions_dir(processed_dir: &Path) -> PathBuf {
    processed_dir.join("versions")
}

/// Write the current manifest and record the version under `<processed_dir>/versions/`.
pub fn save_manifest(
    processed_dir: &Path,
    manifest: &DatasetManifest,
    scaler: &StandardScaler,
) -> Result<PathBuf> {
    let version_path = versions_dir(processed_dir).join(format!("{}.json", manifest.version));
    if version_path.exists() {
        // Preserve the first time this version was seen.
        if let Ok(existing) = read_json::<DatasetManifest>(&version_path) {
            let mut stable = manifest.clone();
            stable.created_at = existing.created_at;
            write_json(&version_path, &stable)?;
            write_json(&manifest_path(processed_dir), &stable)?;
            return Ok(version_path);
        }
    }
    write_json(&version_path, manifest)?;
    write_json(&manifest_path(processed_dir), manifest)?;
    // Keep the scaler next to the version manifest for reproducibility.
    let scaler_path = versions_dir(processed_dir).join(format!("{}.scaler.json", manifest.version));
    write_json(&scaler_path, scaler)?;
    Ok(version_path)
}

pub fn load_manifest(processed_dir: &Path) -> Result<Option<DatasetManifest>> {
    let path = manifest_path(processed_dir);
    if !path.exists() {
        return Ok(None);
    }
    Ok(Some(read_json(&path)?))
}

/// List every recorded dataset version, newest first.
pub fn list_versions(processed_dir: &Path) -> Result<Vec<DatasetManifest>> {
    let dir = versions_dir(processed_dir);
    if !dir.exists() {
        return Ok(Vec::new());
    }
    let mut manifests = Vec::new();
    for entry in fs::read_dir(&dir).with_context(|| format!("Failed to read {}", dir.display()))? {
        let path = entry?.path();
        let file_name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("");
        if file_name.ends_with(".json") && !file_name.ends_with(".scaler.json") && path.is_file() {
            if let Ok(manifest) = read_json::<DatasetManifest>(&path) {
                manifests.push(manifest);
            }
        }
    }
    manifests.sort_by(|a, b| {
        b.created_at
            .cmp(&a.created_at)
            .then_with(|| b.version.cmp(&a.version))
    });
    Ok(manifests)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_id_is_deterministic_and_sensitive_to_inputs() {
        let id = compute_version_id("abc", 4, 3, 42, 0.2, 0.2);
        assert_eq!(id.len(), 16);
        assert!(id.chars().all(|ch| ch.is_ascii_hexdigit()));
        assert_eq!(id, compute_version_id("abc", 4, 3, 42, 0.2, 0.2));
        assert_ne!(id, compute_version_id("abc", 4, 3, 43, 0.2, 0.2));
        assert_ne!(id, compute_version_id("abd", 4, 3, 42, 0.2, 0.2));
        assert_ne!(id, compute_version_id("abc", 5, 3, 42, 0.2, 0.2));
        assert_eq!(sha256_hex(b"abc").len(), 64);
        assert_eq!(chunk_id("a", "b").len(), 64);
    }

    #[test]
    fn manifest_history_preserves_created_at_for_same_version() {
        let dir = tempfile::tempdir().unwrap();
        let scaler = StandardScaler {
            mean: vec![0.0, 0.0],
            std: vec![1.0, 1.0],
        };
        let mut manifest = DatasetManifest {
            version: "v1".into(),
            created_at: 100,
            raw_file: "data/raw/x.csv".into(),
            raw_sha256: "abc".into(),
            format: DataFormat::Csv,
            n_features: 2,
            n_classes: 2,
            seed: 42,
            val_size: 0.2,
            test_size: 0.2,
            n_rows_raw: 10,
            n_rows_used: 10,
            dropped_missing_rows: 0,
            clipped_values: 0,
            train: 6,
            val: 2,
            test: 2,
            features: vec!["f0".into(), "f1".into()],
        };
        save_manifest(dir.path(), &manifest, &scaler).unwrap();
        assert!(dir.path().join("versions").join("v1.scaler.json").exists());

        // Re-running the same version keeps the original timestamp.
        manifest.created_at = 999;
        manifest.n_rows_raw = 11;
        save_manifest(dir.path(), &manifest, &scaler).unwrap();
        let versions = list_versions(dir.path()).unwrap();
        assert_eq!(versions.len(), 1);
        assert_eq!(versions[0].created_at, 100);
        assert_eq!(versions[0].n_rows_raw, 11);
        assert_eq!(load_manifest(dir.path()).unwrap().unwrap().version, "v1");
        assert!(manifest_path(dir.path()).ends_with("manifest.json"));

        let mut newer = manifest.clone();
        newer.version = "v2".into();
        newer.created_at = 200;
        save_manifest(dir.path(), &newer, &scaler).unwrap();
        let versions = list_versions(dir.path()).unwrap();
        assert_eq!(versions.len(), 2);
        assert_eq!(versions[0].version, "v2");
        assert_eq!(versions[1].version, "v1");
    }
}

//! File-based model registry: versioned checkpoints with activate/rollback support.
//!
//! Layout: `<registry_root>/<name>/manifest.json`, `v1.json`, `v2.json`, ...

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::data::versioning::unix_timestamp;
use crate::models::checkpoint::Checkpoint;
use crate::utils::io::{read_json, write_json};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelVersionInfo {
    pub version: u32,
    pub file: String,
    pub created_at: u64,
    pub model_type: String,
    pub val_loss: Option<f64>,
    pub val_accuracy: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset_version: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegistryManifest {
    pub name: String,
    pub active_version: u32,
    pub versions: Vec<ModelVersionInfo>,
}

impl RegistryManifest {
    pub fn active(&self) -> Option<&ModelVersionInfo> {
        self.versions
            .iter()
            .find(|version| version.version == self.active_version)
    }
}

#[derive(Debug, Clone)]
pub struct ModelRegistry {
    root: PathBuf,
}

impl ModelRegistry {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn validate_name(name: &str) -> Result<()> {
        if name.is_empty()
            || name.len() > 64
            || name.contains(['/', '\\', ':', '*', '?', '"', '<', '>', '|'])
            || name == "."
            || name == ".."
        {
            bail!("Invalid model name '{name}' (use letters, digits, '-', '_'; no paths)");
        }
        Ok(())
    }

    pub fn model_dir(&self, name: &str) -> Result<PathBuf> {
        Self::validate_name(name)?;
        Ok(self.root.join(name))
    }

    pub fn manifest_path(&self, name: &str) -> Result<PathBuf> {
        Ok(self.model_dir(name)?.join("manifest.json"))
    }

    pub fn manifest(&self, name: &str) -> Result<RegistryManifest> {
        let path = self.manifest_path(name)?;
        if !path.exists() {
            bail!("Model '{}' is not registered", name);
        }
        read_json(&path)
    }

    pub fn list_names(&self) -> Result<Vec<String>> {
        if !self.root.exists() {
            return Ok(Vec::new());
        }
        let mut names = Vec::new();
        for entry in fs::read_dir(&self.root)
            .with_context(|| format!("Failed to read {}", self.root.display()))?
        {
            let path = entry?.path();
            if path.is_dir() && path.join("manifest.json").exists() {
                if let Some(name) = path.file_name().and_then(|value| value.to_str()) {
                    names.push(name.to_string());
                }
            }
        }
        names.sort();
        Ok(names)
    }

    fn write_manifest(&self, manifest: &RegistryManifest) -> Result<()> {
        write_json(&self.manifest_path(&manifest.name)?, manifest)
    }

    fn next_version(&self, manifest: Option<&RegistryManifest>) -> u32 {
        manifest
            .and_then(|manifest| manifest.versions.iter().map(|v| v.version).max())
            .unwrap_or(0)
            + 1
    }

    /// Register a saved checkpoint file under `name`, making it the active version.
    pub fn register_file(
        &self,
        name: &str,
        checkpoint_path: &Path,
        dataset_version: Option<String>,
    ) -> Result<ModelVersionInfo> {
        let checkpoint = Checkpoint::load(checkpoint_path)?;
        self.register_checkpoint(name, &checkpoint, dataset_version)
    }

    /// Register an in-memory checkpoint under `name`, making it the active version.
    pub fn register_checkpoint(
        &self,
        name: &str,
        checkpoint: &Checkpoint,
        dataset_version: Option<String>,
    ) -> Result<ModelVersionInfo> {
        let dir = self.model_dir(name)?;
        fs::create_dir_all(&dir).with_context(|| format!("Failed to create {}", dir.display()))?;
        let mut manifest = if dir.join("manifest.json").exists() {
            read_json::<RegistryManifest>(&dir.join("manifest.json"))?
        } else {
            RegistryManifest {
                name: name.to_string(),
                active_version: 0,
                versions: Vec::new(),
            }
        };
        let version = self.next_version(Some(&manifest));
        let file = format!("v{version}.json");
        checkpoint.save(&dir.join(&file))?;
        let info = ModelVersionInfo {
            version,
            file,
            created_at: unix_timestamp(),
            model_type: checkpoint.model_type().to_string(),
            val_loss: Some(checkpoint.metadata.val_loss),
            val_accuracy: Some(checkpoint.metadata.val_accuracy),
            dataset_version,
        };
        manifest.versions.push(info.clone());
        manifest.active_version = version;
        manifest.name = name.to_string();
        self.write_manifest(&manifest)?;
        Ok(info)
    }

    pub fn list_versions(&self, name: &str) -> Result<Vec<ModelVersionInfo>> {
        Ok(self.manifest(name)?.versions)
    }

    pub fn resolve(&self, name: &str, version: Option<u32>) -> Result<PathBuf> {
        let manifest = self.manifest(name)?;
        let version = version.unwrap_or(manifest.active_version);
        let info = manifest
            .versions
            .iter()
            .find(|info| info.version == version)
            .ok_or_else(|| anyhow::anyhow!("Model '{}' has no version {}", name, version))?;
        Ok(self.model_dir(name)?.join(&info.file))
    }

    pub fn load_version(&self, name: &str, version: Option<u32>) -> Result<Checkpoint> {
        Checkpoint::load(&self.resolve(name, version)?)
    }

    pub fn activate(&self, name: &str, version: u32) -> Result<ModelVersionInfo> {
        let mut manifest = self.manifest(name)?;
        let info = manifest
            .versions
            .iter()
            .find(|info| info.version == version)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("Model '{}' has no version {}", name, version))?;
        // Make sure the file exists and parses before switching the pointer.
        Checkpoint::load(&self.model_dir(name)?.join(&info.file))?;
        manifest.active_version = version;
        self.write_manifest(&manifest)?;
        Ok(info)
    }

    /// Activate the version registered immediately before the current active one.
    pub fn rollback(&self, name: &str) -> Result<ModelVersionInfo> {
        let manifest = self.manifest(name)?;
        let mut ordered = manifest.versions.clone();
        ordered.sort_by_key(|info| info.version);
        let position = ordered
            .iter()
            .position(|info| info.version == manifest.active_version)
            .ok_or_else(|| anyhow::anyhow!("Active version is missing from manifest"))?;
        if position == 0 {
            bail!(
                "Model '{}' is already on its oldest version (v{})",
                name,
                manifest.active_version
            );
        }
        self.activate(name, ordered[position - 1].version)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::checkpoint::CheckpointMetadata;
    use crate::models::softmax_regression::SoftmaxRegression;

    fn checkpoint(val_accuracy: f64) -> Checkpoint {
        let model = SoftmaxRegression::init(2, 2, 0.0, 0).unwrap();
        let metadata = CheckpointMetadata {
            n_features: 2,
            n_classes: 2,
            l2: 0.0,
            seed: 0,
            best_epoch: 1,
            val_loss: 0.5,
            val_accuracy,
        };
        Checkpoint::new(model, vec![0.0, 0.0], vec![1.0, 1.0], metadata).unwrap()
    }

    #[test]
    fn register_activate_and_rollback() {
        let dir = tempfile::tempdir().unwrap();
        let registry = ModelRegistry::new(dir.path());
        let v1 = registry
            .register_checkpoint("demo", &checkpoint(0.7), None)
            .unwrap();
        assert_eq!(v1.version, 1);
        let v2 = registry
            .register_checkpoint("demo", &checkpoint(0.9), Some("abc".into()))
            .unwrap();
        assert_eq!(v2.version, 2);
        assert_eq!(registry.list_names().unwrap(), vec!["demo".to_string()]);
        assert_eq!(registry.manifest("demo").unwrap().active_version, 2);

        let loaded = registry.load_version("demo", None).unwrap();
        assert_eq!(loaded.metadata.val_accuracy, 0.9);

        let rolled = registry.rollback("demo").unwrap();
        assert_eq!(rolled.version, 1);
        let loaded = registry.load_version("demo", None).unwrap();
        assert_eq!(loaded.metadata.val_accuracy, 0.7);
        assert!(registry.rollback("demo").is_err());

        assert!(registry.activate("demo", 2).is_ok());
        assert!(registry.activate("demo", 99).is_err());
        assert!(registry
            .register_checkpoint("../evil", &checkpoint(0.5), None)
            .is_err());
        assert!(registry
            .register_file("demo", &dir.path().join("missing.json"), None)
            .is_err());
    }
}

use anyhow::{bail, Result};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::language::{
    NeuralBigramLanguageModel, Tokenizer, TransformerConfig, TransformerDecoderLanguageModel,
};

static CHECKPOINT_TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

fn sha256_documents<'a>(documents: impl IntoIterator<Item = &'a str>) -> String {
    let mut hasher = Sha256::new();
    for document in documents {
        let bytes = document.as_bytes();
        hasher.update((bytes.len() as u64).to_be_bytes());
        hasher.update(bytes);
    }
    format!("{:x}", hasher.finalize())
}

/// Persist a complete checkpoint before replacing the destination. A crash or
/// interrupted write must not truncate a previously valid checkpoint.
fn save_json_atomically<T: Serialize>(value: &T, path: &Path) -> Result<()> {
    let bytes = serde_json::to_vec_pretty(value)?;
    write_bytes_atomically(&bytes, path)
}

/// Atomically replace `path` with `bytes` (temp file + rename), so a crash
/// mid-write never truncates a previously valid checkpoint.
fn write_bytes_atomically(bytes: &[u8], path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let file_name = path
        .file_name()
        .ok_or_else(|| anyhow::anyhow!("Checkpoint path must include a file name"))?
        .to_string_lossy();

    for _ in 0..32 {
        let sequence = CHECKPOINT_TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let temporary_path = path.with_file_name(format!(
            ".{file_name}.{}.{}.tmp",
            std::process::id(),
            sequence
        ));
        let mut file = match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary_path)
        {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error.into()),
        };

        let write_result = file.write_all(&bytes).and_then(|()| file.sync_all());
        drop(file);
        if let Err(error) = write_result {
            let _ = std::fs::remove_file(&temporary_path);
            return Err(error.into());
        }
        if let Err(error) = std::fs::rename(&temporary_path, path) {
            let _ = std::fs::remove_file(&temporary_path);
            return Err(error.into());
        }
        return Ok(());
    }

    bail!("Could not allocate a unique temporary checkpoint file")
}

/// Hold out complete documents so validation examples are never used for updates.
pub const DEFAULT_VALIDATION_FRACTION: f64 = 0.2;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LanguageTrainConfig {
    pub epochs: usize,
    pub learning_rate: f64,
    pub hidden_size: usize,
    pub max_vocab: usize,
    pub seed: u64,
}

impl Default for LanguageTrainConfig {
    fn default() -> Self {
        Self {
            epochs: 30,
            learning_rate: 0.05,
            hidden_size: 32,
            max_vocab: 4000,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LanguageEpochMetrics {
    pub epoch: usize,
    /// Kept as `mean_loss` for compatibility with the first baseline reports.
    pub mean_loss: f64,
    pub perplexity: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub validation_loss: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub validation_perplexity: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LanguageTrainReport {
    pub model_type: String,
    pub vocabulary_size: usize,
    pub hidden_size: usize,
    pub training_pairs: usize,
    #[serde(default)]
    pub validation_documents: usize,
    #[serde(default)]
    pub validation_pairs: usize,
    #[serde(default)]
    pub validation_fraction: f64,
    pub trained_steps: usize,
    pub history: Vec<LanguageEpochMetrics>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LanguageCheckpoint {
    pub model: NeuralBigramLanguageModel,
    pub config: LanguageTrainConfig,
    pub report: LanguageTrainReport,
}

impl LanguageCheckpoint {
    pub fn save(&self, path: &Path) -> Result<()> {
        save_json_atomically(self, path)
    }

    pub fn load(path: &Path) -> Result<Self> {
        let mut checkpoint: Self = serde_json::from_slice(&std::fs::read(path)?)?;
        checkpoint.model.tokenizer.rebuild_index();
        Ok(checkpoint)
    }
}

pub fn train_language_model(
    texts: &[String],
    config: &LanguageTrainConfig,
) -> Result<(NeuralBigramLanguageModel, LanguageTrainReport)> {
    let documents: Vec<&str> = texts
        .iter()
        .map(String::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .collect();
    if documents.len() < 2 {
        bail!("Provide at least two non-empty documents; Hana holds out complete documents for validation");
    }
    if config.epochs == 0 || config.hidden_size == 0 || config.max_vocab < 8 {
        bail!("epochs and hidden_size must be > 0; max_vocab must be >= 8");
    }
    if config
        .max_vocab
        .checked_mul(config.hidden_size)
        .is_none_or(|size| size > 1_000_000)
    {
        bail!("max_vocab * hidden_size must not exceed 1,000,000 parameters per projection");
    }
    if !config.learning_rate.is_finite() || config.learning_rate <= 0.0 {
        bail!("learning_rate must be finite and > 0");
    }
    // The document split is deterministic and happens before fitting the
    // tokenizer. Validation-only vocabulary is therefore mapped to UNK.
    let mut indices: Vec<usize> = (0..documents.len()).collect();
    let mut split_rng = StdRng::seed_from_u64(config.seed);
    indices.shuffle(&mut split_rng);
    let validation_documents = ((documents.len() as f64 * DEFAULT_VALIDATION_FRACTION).ceil()
        as usize)
        .clamp(1, documents.len() - 1);
    let (validation_indices, training_indices) = indices.split_at(validation_documents);
    let training_texts: Vec<&str> = training_indices.iter().map(|&i| documents[i]).collect();
    let validation_texts: Vec<&str> = validation_indices.iter().map(|&i| documents[i]).collect();
    let tokenizer = Tokenizer::fit(training_texts.iter().copied(), config.max_vocab)?;
    let training_pairs = make_next_token_pairs(&tokenizer, &training_texts);
    let validation_pairs = make_next_token_pairs(&tokenizer, &validation_texts);
    if training_pairs.is_empty() || validation_pairs.is_empty() {
        bail!("Each train/validation document must contain at least one token");
    }
    let mut pairs = training_pairs.clone();
    let mut model = NeuralBigramLanguageModel::init(tokenizer, config.hidden_size, config.seed)?;
    let mut rng = StdRng::seed_from_u64(config.seed.wrapping_add(1));
    let mut history = Vec::with_capacity(config.epochs);
    for epoch in 1..=config.epochs {
        pairs.shuffle(&mut rng);
        for &(input, target) in &pairs {
            model.train_pair(input, target, config.learning_rate)?;
        }
        // Re-evaluate after the epoch so train and validation losses use the
        // same post-update weights and are directly comparable.
        let mean_loss = mean_pair_loss(&model, &training_pairs)?;
        let validation_loss = mean_pair_loss(&model, &validation_pairs)?;
        history.push(LanguageEpochMetrics {
            epoch,
            mean_loss,
            perplexity: mean_loss.exp(),
            validation_loss: Some(validation_loss),
            validation_perplexity: Some(validation_loss.exp()),
        });
    }
    let report = LanguageTrainReport {
        model_type: "neural_bigram_language_model".to_string(),
        vocabulary_size: model.tokenizer.vocab_size(),
        hidden_size: model.hidden_size,
        training_pairs: training_pairs.len(),
        validation_documents: validation_texts.len(),
        validation_pairs: validation_pairs.len(),
        validation_fraction: validation_texts.len() as f64 / documents.len() as f64,
        trained_steps: model.trained_steps,
        history,
    };
    Ok((model, report))
}

fn make_next_token_pairs(tokenizer: &Tokenizer, texts: &[&str]) -> Vec<(usize, usize)> {
    texts
        .iter()
        .flat_map(|text| {
            let sequence = tokenizer.encode(text);
            sequence
                .windows(2)
                .map(|pair| (pair[0], pair[1]))
                .collect::<Vec<_>>()
        })
        .collect()
}

fn mean_pair_loss(model: &NeuralBigramLanguageModel, pairs: &[(usize, usize)]) -> Result<f64> {
    if pairs.is_empty() {
        bail!("Cannot evaluate loss without next-token pairs");
    }
    let mut total_loss = 0.0;
    for &(input, target) in pairs {
        let probabilities = model.next_token_probabilities(input)?;
        total_loss -= probabilities[target].max(1e-12).ln();
    }
    Ok(total_loss / pairs.len() as f64)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransformerTrainConfig {
    pub epochs: usize,
    pub learning_rate: f64,
    pub d_model: usize,
    pub n_heads: usize,
    #[serde(default = "default_transformer_layers")]
    pub n_layers: usize,
    pub max_seq_len: usize,
    pub ff_hidden_size: usize,
    pub max_vocab: usize,
    #[serde(default = "default_transformer_batch_size")]
    pub batch_size: usize,
    pub seed: u64,
    /// Stop training after this many epochs without validation-loss
    /// improvement. `0` disables early stopping (`epochs` is then exact).
    #[serde(default = "default_early_stopping_patience")]
    pub early_stopping_patience: usize,
    /// Return the snapshot from the epoch with the lowest validation loss
    /// instead of the final epoch. Prevents a long run from returning a
    /// heavily overfitted model (validation loss exploding past its best).
    #[serde(default = "default_select_best_validation")]
    pub select_best_validation_checkpoint: bool,
    /// Use rotary position embeddings instead of relying only on learned
    /// absolute positions. Default `false` (compatible with old checkpoints).
    #[serde(default)]
    pub use_rope: bool,
}

fn default_transformer_layers() -> usize {
    1
}

fn default_transformer_batch_size() -> usize {
    1
}

fn default_early_stopping_patience() -> usize {
    6
}

fn default_select_best_validation() -> bool {
    true
}

impl Default for TransformerTrainConfig {
    fn default() -> Self {
        Self {
            epochs: 10,
            learning_rate: 0.001,
            d_model: 32,
            n_heads: 4,
            n_layers: 1,
            max_seq_len: 64,
            ff_hidden_size: 128,
            max_vocab: 4000,
            batch_size: default_transformer_batch_size(),
            seed: 42,
            early_stopping_patience: default_early_stopping_patience(),
            select_best_validation_checkpoint: default_select_best_validation(),
            use_rope: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransformerEpochMetrics {
    pub epoch: usize,
    pub train_loss: f64,
    pub train_perplexity: f64,
    pub validation_loss: f64,
    pub validation_perplexity: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransformerTrainReport {
    pub model_type: String,
    pub architecture: String,
    #[serde(default = "default_transformer_task")]
    pub task_type: String,
    #[serde(default = "legacy_transformer_tokenizer")]
    pub tokenizer_type: String,
    pub vocabulary_size: usize,
    pub parameter_count: usize,
    pub d_model: usize,
    pub n_heads: usize,
    #[serde(default = "default_transformer_layers")]
    pub n_layers: usize,
    pub max_seq_len: usize,
    pub training_examples: usize,
    pub validation_documents: usize,
    pub validation_examples: usize,
    pub validation_fraction: f64,
    pub trained_steps: usize,
    #[serde(default)]
    pub training_data_sha256: String,
    #[serde(default)]
    pub validation_data_sha256: String,
    #[serde(default = "default_transformer_batch_size")]
    pub batch_size: usize,
    #[serde(default)]
    pub cpu_parallel_workers: usize,
    #[serde(default)]
    pub optimizer_updates: usize,
    #[serde(default)]
    pub estimated_persistent_model_bytes: usize,
    #[serde(default)]
    pub estimated_gradient_buffer_bytes: usize,
    #[serde(default)]
    pub estimated_activation_cache_bytes: usize,
    #[serde(default)]
    pub estimated_peak_training_bytes: usize,
    /// 1-indexed epoch with the lowest validation loss in `history`
    /// (`0` for reports written before best-epoch tracking).
    #[serde(default)]
    pub best_epoch: usize,
    #[serde(default)]
    pub best_validation_loss: f64,
    #[serde(default)]
    pub stopped_early: bool,
    pub history: Vec<TransformerEpochMetrics>,
}

/// (epoch, validation_loss) of the lowest-validation-loss history entry.
fn best_history_epoch(history: &[TransformerEpochMetrics]) -> (usize, f64) {
    history
        .iter()
        .min_by(|a, b| {
            a.validation_loss
                .partial_cmp(&b.validation_loss)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|m| (m.epoch, m.validation_loss))
        .unwrap_or((0, 0.0))
}

fn default_transformer_task() -> String {
    "next_token_language_modeling".to_string()
}

fn legacy_transformer_tokenizer() -> String {
    "whitespace_legacy".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransformerCheckpoint {
    pub model: TransformerDecoderLanguageModel,
    pub config: TransformerTrainConfig,
    pub report: TransformerTrainReport,
}

impl TransformerCheckpoint {
    pub fn save(&self, path: &Path) -> Result<()> {
        save_json_atomically(self, path)
    }

    /// Binary safetensors storage: the three f64 vectors as tensors plus a
    /// `hana_meta` metadata entry holding tokenizer/configs/report JSON.
    /// Far smaller and faster to load than the pretty-printed JSON form.
    pub fn save_safetensors(&self, path: &Path) -> Result<()> {
        use safetensors::tensor::{Dtype, TensorView};
        fn f64_bytes(values: &[f64]) -> Vec<u8> {
            values.iter().flat_map(|v| v.to_le_bytes()).collect()
        }
        let parameters_bytes = f64_bytes(&self.model.parameters);
        let first_moment_bytes = f64_bytes(self.model.optimizer_moments().0);
        let second_moment_bytes = f64_bytes(self.model.optimizer_moments().1);
        let mut tensors = std::collections::HashMap::new();
        tensors.insert(
            "parameters",
            TensorView::new(
                Dtype::F64,
                vec![self.model.parameters.len()],
                &parameters_bytes,
            )?,
        );
        tensors.insert(
            "first_moment",
            TensorView::new(
                Dtype::F64,
                vec![first_moment_bytes.len() / 8],
                &first_moment_bytes,
            )?,
        );
        tensors.insert(
            "second_moment",
            TensorView::new(
                Dtype::F64,
                vec![second_moment_bytes.len() / 8],
                &second_moment_bytes,
            )?,
        );
        let meta = serde_json::json!({
            "model": {
                "tokenizer": self.model.tokenizer,
                "config": self.model.config,
                "trained_steps": self.model.trained_steps,
                "optimizer_step": self.model.optimizer_step_count(),
            },
            "checkpoint_config": self.config,
            "report": self.report,
        });
        let mut metadata = std::collections::HashMap::new();
        metadata.insert("hana_meta".to_string(), serde_json::to_string(&meta)?);
        let bytes = safetensors::serialize(&tensors, &Some(metadata))
            .map_err(|e| anyhow::anyhow!("safetensors serialize failed: {e}"))?;
        write_bytes_atomically(&bytes, path)
    }

    pub fn load_safetensors(path: &Path) -> Result<Self> {
        use safetensors::tensor::Dtype;
        let bytes = std::fs::read(path)?;
        let view = safetensors::SafeTensors::deserialize(&bytes)
            .map_err(|e| anyhow::anyhow!("safetensors deserialize failed: {e}"))?;
        fn f64_vec(view: &safetensors::SafeTensors<'_>, name: &str) -> Result<Vec<f64>> {
            let tensor = view
                .tensor(name)
                .map_err(|e| anyhow::anyhow!("safetensors tensor {name}: {e}"))?;
            if tensor.dtype() != Dtype::F64 {
                bail!("safetensors tensor {name} must be F64");
            }
            let data = tensor.data();
            if data.len() % 8 != 0 {
                bail!("safetensors tensor {name} byte length is not a multiple of 8");
            }
            Ok(data
                .chunks_exact(8)
                .map(|chunk| f64::from_le_bytes(chunk.try_into().unwrap()))
                .collect())
        }
        // User metadata lives in the JSON header under "__metadata__";
        // safetensors 0.4 does not expose it via a SafeTensors accessor.
        if bytes.len() < 8 {
            bail!("safetensors file too small for header");
        }
        let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        if bytes.len() < 8 + header_len {
            bail!("safetensors header length exceeds file size");
        }
        let header_json: serde_json::Value =
            serde_json::from_slice(&bytes[8..8 + header_len])?;
        let meta_str = header_json["__metadata__"]["hana_meta"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("safetensors file lacks hana_meta metadata"))?;
        let meta: serde_json::Value = serde_json::from_str(meta_str)?;
        let mut tokenizer: crate::language::Tokenizer =
            serde_json::from_value(meta["model"]["tokenizer"].clone())?;
        tokenizer.rebuild_index();
        let model_config: TransformerConfig =
            serde_json::from_value(meta["model"]["config"].clone())?;
        let config: TransformerTrainConfig =
            serde_json::from_value(meta["checkpoint_config"].clone())?;
        let report: TransformerTrainReport =
            serde_json::from_value(meta["report"].clone())?;
        let model = TransformerDecoderLanguageModel::from_parts(
            tokenizer,
            model_config,
            f64_vec(&view, "parameters")?,
            f64_vec(&view, "first_moment")?,
            f64_vec(&view, "second_moment")?,
            meta["model"]["trained_steps"].as_u64().unwrap_or(0) as usize,
            meta["model"]["optimizer_step"].as_u64().unwrap_or(0) as usize,
        )?;
        Ok(Self {
            model,
            config,
            report,
        })
    }

    pub fn load(path: &Path) -> Result<Self> {
        if path
            .extension()
            .map(|ext| ext.eq_ignore_ascii_case("safetensors"))
            .unwrap_or(false)
        {
            return Self::load_safetensors(path);
        }
        let mut checkpoint: Self = serde_json::from_slice(&std::fs::read(path)?)?;
        checkpoint.model.tokenizer.rebuild_index();
        checkpoint.model.validate_checkpoint_state()?;
        Ok(checkpoint)
    }
}

#[derive(Debug, Clone)]
struct TransformerExample {
    context: Vec<usize>,
    target: usize,
}

fn train_transformer_examples_in_batches(
    model: &mut TransformerDecoderLanguageModel,
    examples: &[TransformerExample],
    batch_size: usize,
    learning_rate: f64,
) -> Result<usize> {
    if !(1..=1024).contains(&batch_size) {
        bail!("Transformer batch_size must be between 1 and 1024");
    }
    let mut updates = 0;
    for chunk in examples.chunks(batch_size) {
        let batch: Vec<(&[usize], usize)> = chunk
            .iter()
            .map(|example| (example.context.as_slice(), example.target))
            .collect();
        model.train_batch(&batch, learning_rate)?;
        updates += 1;
    }
    Ok(updates)
}

pub fn train_transformer_language_model(
    texts: &[String],
    config: &TransformerTrainConfig,
) -> Result<(TransformerDecoderLanguageModel, TransformerTrainReport)> {
    let documents: Vec<&str> = texts
        .iter()
        .map(String::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .collect();
    if documents.len() < 2 {
        bail!("Provide at least two non-empty documents for Transformer train/validation split");
    }
    if config.epochs == 0
        || config.epochs > 500
        || config.max_vocab < 8
        || !(1..=8).contains(&config.n_layers)
        || !(1..=1024).contains(&config.batch_size)
    {
        bail!("epochs must be 1..500, max_vocab >= 8, n_layers 1..8 and batch_size 1..1024");
    }
    if !config.learning_rate.is_finite() || config.learning_rate <= 0.0 {
        bail!("learning_rate must be finite and > 0");
    }
    let mut indices: Vec<usize> = (0..documents.len()).collect();
    let mut split_rng = StdRng::seed_from_u64(config.seed);
    indices.shuffle(&mut split_rng);
    let validation_documents = ((documents.len() as f64 * DEFAULT_VALIDATION_FRACTION).ceil()
        as usize)
        .clamp(1, documents.len() - 1);
    let (validation_indices, training_indices) = indices.split_at(validation_documents);
    let training_texts: Vec<String> = training_indices
        .iter()
        .map(|&i| documents[i].to_string())
        .collect();
    let validation_texts: Vec<String> = validation_indices
        .iter()
        .map(|&i| documents[i].to_string())
        .collect();
    train_transformer_language_model_with_split(&training_texts, &validation_texts, config)
}

/// Train on a persisted source-group split. The caller is responsible for
/// keeping the test partition out of both arguments; tokenizer fitting uses
/// training documents only.
pub fn train_transformer_language_model_with_split(
    training_documents: &[String],
    validation_documents: &[String],
    config: &TransformerTrainConfig,
) -> Result<(TransformerDecoderLanguageModel, TransformerTrainReport)> {
    let training_texts: Vec<&str> = training_documents
        .iter()
        .map(String::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .collect();
    let validation_texts: Vec<&str> = validation_documents
        .iter()
        .map(String::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .collect();
    if training_texts.is_empty() || validation_texts.is_empty() {
        bail!("Explicit Transformer split requires non-empty train and validation documents");
    }
    if config.epochs == 0
        || config.epochs > 500
        || config.max_vocab < 8
        || !(1..=8).contains(&config.n_layers)
        || !(1..=1024).contains(&config.batch_size)
    {
        bail!("epochs must be 1..500, max_vocab >= 8, n_layers 1..8 and batch_size 1..1024");
    }
    if !config.learning_rate.is_finite() || config.learning_rate <= 0.0 {
        bail!("learning_rate must be finite and > 0");
    }
    let transformer_config = TransformerConfig {
        d_model: config.d_model,
        n_heads: config.n_heads,
        n_layers: config.n_layers,
        max_seq_len: config.max_seq_len,
        ff_hidden_size: config.ff_hidden_size,
        seed: config.seed,
        use_rope: config.use_rope,
    };
    // Transformer training uses character-level BPE so Vietnamese UTF-8
    // characters can be composed into frequent subword units. The legacy
    // bigram trainer intentionally keeps its whitespace tokenizer.
    let tokenizer = Tokenizer::fit_bpe(training_texts.iter().copied(), config.max_vocab)?;
    let mut model = TransformerDecoderLanguageModel::init(tokenizer, transformer_config)?;
    let mut training_sequences =
        make_document_sequences(&model.tokenizer, &training_texts, config.max_seq_len);
    let validation_sequences =
        make_document_sequences(&model.tokenizer, &validation_texts, config.max_seq_len);
    if training_sequences.is_empty() || validation_sequences.is_empty() {
        bail!("Each Transformer train/validation document must contain at least one token");
    }
    let training_targets = supervised_target_count(&training_sequences);
    let validation_targets = supervised_target_count(&validation_sequences);
    let total_steps = training_targets
        .checked_mul(config.epochs)
        .ok_or_else(|| anyhow::anyhow!("Transformer training step count overflow"))?;
    if total_steps > 5_000_000 {
        bail!("Transformer job exceeds the 5,000,000 training-step safety limit; reduce epochs or corpus size");
    }
    let mut rng = StdRng::seed_from_u64(config.seed.wrapping_add(1));
    let mut history = Vec::with_capacity(config.epochs);
    let mut optimizer_updates = 0;
    for epoch in 1..=config.epochs {
        training_sequences.shuffle(&mut rng);
        optimizer_updates += train_transformer_sequences_in_batches(
            &mut model,
            &training_sequences,
            config.batch_size,
            config.learning_rate,
        )?;
        let train_loss = mean_sequence_loss(&model, &training_sequences)?;
        let validation_loss = mean_sequence_loss(&model, &validation_sequences)?;
        history.push(TransformerEpochMetrics {
            epoch,
            train_loss,
            train_perplexity: train_loss.exp(),
            validation_loss,
            validation_perplexity: validation_loss.exp(),
        });
    }
    let memory_estimate = TransformerDecoderLanguageModel::estimate_training_memory(
        &model.config,
        model.tokenizer.vocab_size(),
        config.batch_size,
    )?;
    let (best_epoch, best_validation_loss) = best_history_epoch(&history);
    let report = TransformerTrainReport {
        model_type: "hana_transformer_decoder".to_string(),
        architecture: format!(
            "{}_block_decoder_only_causal_multi_head_attention",
            config.n_layers
        ),
        task_type: "next_token_language_modeling".to_string(),
        tokenizer_type: "character_bpe".to_string(),
        vocabulary_size: model.tokenizer.vocab_size(),
        parameter_count: model.parameter_count(),
        d_model: config.d_model,
        n_heads: config.n_heads,
        n_layers: config.n_layers,
        max_seq_len: config.max_seq_len,
        training_examples: training_targets,
        validation_documents: validation_texts.len(),
        validation_examples: validation_targets,
        validation_fraction: validation_texts.len() as f64
            / (training_texts.len() + validation_texts.len()) as f64,
        trained_steps: model.trained_steps,
        training_data_sha256: sha256_documents(training_texts.iter().copied()),
        validation_data_sha256: sha256_documents(validation_texts.iter().copied()),
        batch_size: config.batch_size,
        cpu_parallel_workers: TransformerDecoderLanguageModel::cpu_training_worker_count(
            config.batch_size,
        ),
        optimizer_updates,
        estimated_persistent_model_bytes: memory_estimate.persistent_model_bytes,
        estimated_gradient_buffer_bytes: memory_estimate.gradient_buffer_bytes,
        estimated_activation_cache_bytes: memory_estimate.activation_cache_bytes,
        estimated_peak_training_bytes: memory_estimate.estimated_peak_training_bytes,
        best_epoch,
        best_validation_loss,
        stopped_early: false,
        history,
    };
    Ok((model, report))
}

/// Resume a next-token Transformer checkpoint on the exact same persisted
/// train/validation split. Model weights, AdamW moments and optimizer clock are
/// preserved. Epoch shuffles are deterministically replayed from the original
/// seed so a checkpoint saved at an epoch boundary can continue the same
/// training sequence with the same binary and rand implementation.
pub fn resume_transformer_language_model_with_split(
    checkpoint: &TransformerCheckpoint,
    training_documents: &[String],
    validation_documents: &[String],
    additional_epochs: usize,
    learning_rate: f64,
    batch_size: usize,
) -> Result<TransformerCheckpoint> {
    if checkpoint.report.task_type != "next_token_language_modeling" {
        bail!("Only a next-token pretraining checkpoint can be resumed by this function");
    }
    if checkpoint.report.history.is_empty()
        || checkpoint.config.epochs != checkpoint.report.history.len()
        || checkpoint
            .report
            .history
            .iter()
            .enumerate()
            .any(|(index, metric)| metric.epoch != index + 1)
    {
        bail!("Checkpoint does not contain a complete contiguous epoch history");
    }
    if checkpoint.model.trained_steps > 0 && checkpoint.model.optimizer_step_count() == 0 {
        bail!("Checkpoint is missing the AdamW optimizer clock and cannot be resumed safely");
    }
    if checkpoint.config.d_model != checkpoint.model.config.d_model
        || checkpoint.config.n_heads != checkpoint.model.config.n_heads
        || checkpoint.config.n_layers != checkpoint.model.config.n_layers
        || checkpoint.config.max_seq_len != checkpoint.model.config.max_seq_len
        || checkpoint.config.ff_hidden_size != checkpoint.model.config.ff_hidden_size
        || checkpoint.config.seed != checkpoint.model.config.seed
        || checkpoint.config.use_rope != checkpoint.model.config.use_rope
    {
        bail!("Checkpoint training configuration does not match its saved Transformer model");
    }
    if additional_epochs == 0 || additional_epochs > 500 {
        bail!("additional_epochs must be between 1 and 500");
    }
    if !learning_rate.is_finite() || learning_rate <= 0.0 {
        bail!("learning_rate must be finite and > 0");
    }
    if !(1..=1024).contains(&batch_size) {
        bail!("batch_size must be between 1 and 1024");
    }

    let training_texts: Vec<&str> = training_documents
        .iter()
        .map(String::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .collect();
    let validation_texts: Vec<&str> = validation_documents
        .iter()
        .map(String::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .collect();
    if training_texts.is_empty() || validation_texts.is_empty() {
        bail!("Resume requires the original non-empty train and validation documents");
    }
    if checkpoint.report.training_data_sha256.is_empty()
        || checkpoint.report.validation_data_sha256.is_empty()
    {
        bail!("Checkpoint has no train/validation data fingerprints; safe resume cannot verify the original split");
    }
    if sha256_documents(training_texts.iter().copied()) != checkpoint.report.training_data_sha256
        || sha256_documents(validation_texts.iter().copied())
            != checkpoint.report.validation_data_sha256
    {
        bail!("Resume documents do not match the original train/validation split fingerprints");
    }

    let mut model = checkpoint.model.clone();
    model.validate_checkpoint_state()?;
    let mut training_sequences =
        make_document_sequences(&model.tokenizer, &training_texts, model.config.max_seq_len);
    let validation_sequences =
        make_document_sequences(&model.tokenizer, &validation_texts, model.config.max_seq_len);
    if training_sequences.is_empty() || validation_sequences.is_empty() {
        bail!("Resume split must produce train and validation next-token examples");
    }
    let training_targets = supervised_target_count(&training_sequences);
    let validation_targets = supervised_target_count(&validation_sequences);
    let total_steps = training_targets
        .checked_mul(additional_epochs)
        .ok_or_else(|| anyhow::anyhow!("Resume training step count overflow"))?;
    if total_steps > 5_000_000 {
        bail!("Resume job exceeds the 5,000,000 training-step safety limit");
    }

    let completed_epochs = checkpoint.report.history.len();
    let total_epochs = completed_epochs
        .checked_add(additional_epochs)
        .ok_or_else(|| anyhow::anyhow!("Total epoch count overflow"))?;
    if total_epochs > 500 {
        bail!("Resumed Transformer job would exceed the 500 epoch safety limit");
    }

    let mut rng = StdRng::seed_from_u64(checkpoint.config.seed.wrapping_add(1));
    for _ in 0..completed_epochs {
        training_sequences.shuffle(&mut rng);
    }

    let mut report = checkpoint.report.clone();
    let initial_optimizer_updates = model.optimizer_step_count();
    for epoch in completed_epochs + 1..=total_epochs {
        training_sequences.shuffle(&mut rng);
        train_transformer_sequences_in_batches(
            &mut model,
            &training_sequences,
            batch_size,
            learning_rate,
        )?;
        let train_loss = mean_sequence_loss(&model, &training_sequences)?;
        let validation_loss = mean_sequence_loss(&model, &validation_sequences)?;
        report.history.push(TransformerEpochMetrics {
            epoch,
            train_loss,
            train_perplexity: train_loss.exp(),
            validation_loss,
            validation_perplexity: validation_loss.exp(),
        });
    }

    let memory_estimate = TransformerDecoderLanguageModel::estimate_training_memory(
        &model.config,
        model.tokenizer.vocab_size(),
        batch_size,
    )?;
    let mut config = checkpoint.config.clone();
    config.epochs = total_epochs;
    config.learning_rate = learning_rate;
    config.batch_size = batch_size;

    report.vocabulary_size = model.tokenizer.vocab_size();
    report.parameter_count = model.parameter_count();
    report.training_examples = training_targets;
    report.validation_documents = validation_texts.len();
    report.validation_examples = validation_targets;
    let (resumed_best_epoch, resumed_best_val) = best_history_epoch(&report.history);
    report.best_epoch = resumed_best_epoch;
    report.best_validation_loss = resumed_best_val;
    report.stopped_early = false;
    report.validation_fraction =
        validation_texts.len() as f64 / (training_texts.len() + validation_texts.len()) as f64;
    report.trained_steps = model.trained_steps;
    report.batch_size = batch_size;
    report.cpu_parallel_workers =
        TransformerDecoderLanguageModel::cpu_training_worker_count(batch_size);
    report.optimizer_updates = model.optimizer_step_count();
    report.estimated_persistent_model_bytes = memory_estimate.persistent_model_bytes;
    report.estimated_gradient_buffer_bytes = memory_estimate.gradient_buffer_bytes;
    report.estimated_activation_cache_bytes = memory_estimate.activation_cache_bytes;
    report.estimated_peak_training_bytes = memory_estimate.estimated_peak_training_bytes;

    // Keep the local count visible in diagnostics while the report stores the
    // cumulative optimizer clock from the checkpointed model.
    debug_assert!(
        model.optimizer_step_count() > initial_optimizer_updates,
        "resume should apply at least one optimizer update"
    );
    Ok(TransformerCheckpoint {
        model,
        config,
        report,
    })
}

/// Evaluate next-token loss on a completely held-out document partition.
/// This function never updates model parameters.
pub fn evaluate_transformer_language_model(
    model: &TransformerDecoderLanguageModel,
    texts: &[String],
) -> Result<(f64, f64, usize)> {
    let documents: Vec<&str> = texts
        .iter()
        .map(String::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .collect();
    if documents.is_empty() {
        bail!("Cannot evaluate Transformer without held-out documents");
    }
    let examples =
        make_transformer_examples(&model.tokenizer, &documents, model.config.max_seq_len);
    if examples.is_empty() {
        bail!("Held-out documents do not produce any next-token examples");
    }
    let loss = mean_transformer_loss(model, &examples)?;
    Ok((loss, loss.exp(), examples.len()))
}

/// One supervised instruction/response pair for assistant-only fine-tuning.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct InstructionRecord {
    pub instruction: String,
    #[serde(default)]
    pub input: String,
    pub response: String,
}

/// Read JSONL records without silently accepting malformed or empty examples.
pub fn read_instruction_jsonl(path: &Path) -> Result<Vec<InstructionRecord>> {
    read_instruction_jsonl_with_min_records(path, 2)
}

/// Read one persisted SFT partition. A validation partition may legitimately
/// contain a single record even though a combined dataset needs at least two.
pub fn read_instruction_jsonl_partition(path: &Path) -> Result<Vec<InstructionRecord>> {
    read_instruction_jsonl_with_min_records(path, 1)
}

fn read_instruction_jsonl_with_min_records(
    path: &Path,
    minimum_records: usize,
) -> Result<Vec<InstructionRecord>> {
    let contents = std::fs::read_to_string(path)?;
    let mut records = Vec::new();
    for (line_index, raw_line) in contents.lines().enumerate() {
        // PowerShell 5.1's `Set-Content -Encoding utf8` writes a UTF-8 BOM.
        // Accept it on the first JSONL record while keeping the file UTF-8.
        let line = if line_index == 0 {
            raw_line.trim_start_matches('\u{feff}')
        } else {
            raw_line
        };
        if line.trim().is_empty() {
            continue;
        }
        let record: InstructionRecord = serde_json::from_str(line).map_err(|error| {
            anyhow::anyhow!(
                "Invalid instruction JSONL at line {}: {error}",
                line_index + 1
            )
        })?;
        if record.instruction.trim().is_empty() {
            bail!(
                "Instruction JSONL line {} has an empty instruction",
                line_index + 1
            );
        }
        if record.response.trim().is_empty() {
            bail!(
                "Instruction JSONL line {} has an empty response",
                line_index + 1
            );
        }
        if record.instruction.len() > 64 * 1024
            || record.input.len() > 64 * 1024
            || record.response.len() > 64 * 1024
        {
            bail!(
                "Instruction JSONL line {} exceeds the 64 KiB per-field limit",
                line_index + 1
            );
        }
        records.push(record);
    }
    if records.len() < minimum_records {
        bail!("Instruction JSONL must contain at least {minimum_records} valid record(s)");
    }
    Ok(records)
}

fn instruction_prompt(record: &InstructionRecord) -> String {
    if record.input.trim().is_empty() {
        format!("Người dùng: {}\nHana:", record.instruction.trim())
    } else {
        format!(
            "Người dùng: {}\nThông tin: {}\nHana:",
            record.instruction.trim(),
            record.input.trim()
        )
    }
}

/// Fine-tune a randomly initialized Transformer on assistant responses only.
/// Prompt tokens are context, never supervised targets.
pub fn train_transformer_instruction_model(
    records: &[InstructionRecord],
    config: &TransformerTrainConfig,
) -> Result<(TransformerDecoderLanguageModel, TransformerTrainReport)> {
    let valid_records: Vec<InstructionRecord> = records
        .iter()
        .filter(|record| {
            !record.instruction.trim().is_empty() && !record.response.trim().is_empty()
        })
        .cloned()
        .collect();
    if valid_records.len() < 2 {
        bail!("Provide at least two non-empty instruction/response records");
    }
    let mut indices: Vec<usize> = (0..valid_records.len()).collect();
    let mut split_rng = StdRng::seed_from_u64(config.seed);
    indices.shuffle(&mut split_rng);
    let validation_count = ((valid_records.len() as f64 * DEFAULT_VALIDATION_FRACTION).ceil()
        as usize)
        .clamp(1, valid_records.len() - 1);
    let (validation_indices, training_indices) = indices.split_at(validation_count);
    train_transformer_instruction_model_with_split(
        &valid_records,
        training_indices,
        validation_indices,
        config,
    )
}

/// Train using a persisted, caller-provided record split. Indices refer to the
/// original `records` slice; the two partitions must be disjoint and exhaustive
/// over the selected records. Tokenizer fitting remains train-only.
pub fn train_transformer_instruction_model_with_split(
    records: &[InstructionRecord],
    training_indices: &[usize],
    validation_indices: &[usize],
    config: &TransformerTrainConfig,
) -> Result<(TransformerDecoderLanguageModel, TransformerTrainReport)> {
    if records.len() < 2
        || records
            .iter()
            .any(|record| record.instruction.trim().is_empty() || record.response.trim().is_empty())
    {
        bail!("Provide at least two non-empty instruction/response records");
    }
    let records: Vec<&InstructionRecord> = records.iter().collect();
    if config.epochs == 0
        || config.epochs > 500
        || config.max_vocab < Tokenizer::minimum_bpe_vocab_size()
        || !(1..=8).contains(&config.n_layers)
        || !(1..=1024).contains(&config.batch_size)
    {
        bail!(
            "epochs must be 1..500, max_vocab must be >= {}, n_layers 1..8 and batch_size 1..1024",
            Tokenizer::minimum_bpe_vocab_size()
        );
    }
    if !config.learning_rate.is_finite() || config.learning_rate <= 0.0 {
        bail!("learning_rate must be finite and > 0");
    }

    if training_indices.is_empty() || validation_indices.is_empty() {
        bail!("Explicit instruction split requires non-empty train and validation partitions");
    }
    let mut selected = std::collections::HashSet::new();
    for &index in training_indices.iter().chain(validation_indices.iter()) {
        if index >= records.len() || !selected.insert(index) {
            bail!("Explicit instruction split contains an invalid or repeated record index");
        }
    }
    if selected.len() != records.len() {
        bail!("Explicit instruction split must cover every record exactly once");
    }
    let training_records: Vec<&InstructionRecord> =
        training_indices.iter().map(|&i| records[i]).collect();
    let validation_records: Vec<&InstructionRecord> =
        validation_indices.iter().map(|&i| records[i]).collect();

    let training_texts: Vec<String> = training_records
        .iter()
        .map(|record| format!("{} {}", instruction_prompt(record), record.response.trim()))
        .collect();
    let tokenizer =
        Tokenizer::fit_bpe(training_texts.iter().map(String::as_str), config.max_vocab)?;
    let transformer_config = TransformerConfig {
        d_model: config.d_model,
        n_heads: config.n_heads,
        n_layers: config.n_layers,
        max_seq_len: config.max_seq_len,
        ff_hidden_size: config.ff_hidden_size,
        seed: config.seed,
        use_rope: config.use_rope,
    };
    let mut model = TransformerDecoderLanguageModel::init(tokenizer, transformer_config)?;
    let training_sequences =
        make_instruction_sequences(&model.tokenizer, &training_records, config.max_seq_len);
    let validation_sequences =
        make_instruction_sequences(&model.tokenizer, &validation_records, config.max_seq_len);
    let training_targets = supervised_target_count(&training_sequences);
    let validation_targets = supervised_target_count(&validation_sequences);
    if training_sequences.is_empty() || validation_sequences.is_empty() {
        bail!("Each train/validation record must produce at least one assistant response token");
    }
    let total_steps = training_targets
        .checked_mul(config.epochs)
        .ok_or_else(|| anyhow::anyhow!("Instruction training step count overflow"))?;
    if total_steps > 5_000_000 {
        bail!("Instruction job exceeds the 5,000,000 training-step safety limit");
    }
    let mut examples = training_sequences.clone();
    let mut rng = StdRng::seed_from_u64(config.seed.wrapping_add(1));
    let mut history = Vec::with_capacity(config.epochs);
    let mut optimizer_updates = 0;
    let mut best_validation_loss = f64::INFINITY;
    let mut best_snapshot: Option<TransformerDecoderLanguageModel> = None;
    let mut best_optimizer_updates = 0usize;
    let mut stale_epochs = 0usize;
    for epoch in 1..=config.epochs {
        examples.shuffle(&mut rng);
        optimizer_updates += train_transformer_sequences_in_batches(
            &mut model,
            &examples,
            config.batch_size,
            config.learning_rate,
        )?;
        let train_loss = mean_sequence_loss(&model, &training_sequences)?;
        let validation_loss = mean_sequence_loss(&model, &validation_sequences)?;
        history.push(TransformerEpochMetrics {
            epoch,
            train_loss,
            train_perplexity: train_loss.exp(),
            validation_loss,
            validation_perplexity: validation_loss.exp(),
        });
        if validation_loss < best_validation_loss {
            best_validation_loss = validation_loss;
            stale_epochs = 0;
            if config.select_best_validation_checkpoint {
                best_snapshot = Some(model.clone());
                best_optimizer_updates = optimizer_updates;
            }
        } else {
            stale_epochs += 1;
            if config.early_stopping_patience > 0
                && stale_epochs >= config.early_stopping_patience
            {
                break;
            }
        }
    }
    let (best_epoch, best_validation_loss) = best_history_epoch(&history);
    let stopped_early = history.len() < config.epochs;
    let (model, optimizer_updates) = match best_snapshot {
        Some(snapshot) if config.select_best_validation_checkpoint => {
            (snapshot, best_optimizer_updates)
        }
        _ => (model, optimizer_updates),
    };
    let memory_estimate = TransformerDecoderLanguageModel::estimate_training_memory(
        &model.config,
        model.tokenizer.vocab_size(),
        config.batch_size,
    )?;
    let report = TransformerTrainReport {
        model_type: "hana_transformer_decoder".to_string(),
        architecture: format!(
            "{}_block_decoder_only_causal_multi_head_attention",
            config.n_layers
        ),
        task_type: "assistant_only_instruction_finetuning".to_string(),
        tokenizer_type: "character_bpe".to_string(),
        vocabulary_size: model.tokenizer.vocab_size(),
        parameter_count: model.parameter_count(),
        d_model: config.d_model,
        n_heads: config.n_heads,
        n_layers: config.n_layers,
        max_seq_len: config.max_seq_len,
        training_examples: training_targets,
        validation_documents: validation_records.len(),
        validation_examples: validation_targets,
        validation_fraction: validation_records.len() as f64 / records.len() as f64,
        trained_steps: model.trained_steps,
        training_data_sha256: sha256_documents(
            training_records
                .iter()
                .map(|record| format!("{} {}", instruction_prompt(record), record.response.trim()))
                .collect::<Vec<_>>()
                .iter()
                .map(String::as_str),
        ),
        validation_data_sha256: sha256_documents(
            validation_records
                .iter()
                .map(|record| format!("{} {}", instruction_prompt(record), record.response.trim()))
                .collect::<Vec<_>>()
                .iter()
                .map(String::as_str),
        ),
        batch_size: config.batch_size,
        cpu_parallel_workers: TransformerDecoderLanguageModel::cpu_training_worker_count(
            config.batch_size,
        ),
        optimizer_updates,
        estimated_persistent_model_bytes: memory_estimate.persistent_model_bytes,
        estimated_gradient_buffer_bytes: memory_estimate.gradient_buffer_bytes,
        estimated_activation_cache_bytes: memory_estimate.activation_cache_bytes,
        estimated_peak_training_bytes: memory_estimate.estimated_peak_training_bytes,
        best_epoch,
        best_validation_loss,
        stopped_early,
        history,
    };
    Ok((model, report))
}

/// Resume a from-scratch assistant-only SFT checkpoint on the exact same
/// ordered train/validation records. This intentionally excludes SFT runs
/// layered on a pretrained checkpoint until their step accounting has a
/// separate, explicit contract.
pub fn resume_transformer_instruction_model_with_split(
    checkpoint: &TransformerCheckpoint,
    records: &[InstructionRecord],
    training_indices: &[usize],
    validation_indices: &[usize],
    additional_epochs: usize,
    learning_rate: f64,
    batch_size: usize,
) -> Result<TransformerCheckpoint> {
    if checkpoint.report.task_type != "assistant_only_instruction_finetuning" {
        bail!("Only a from-scratch assistant-only SFT checkpoint can be resumed by this function");
    }
    if checkpoint.report.history.is_empty()
        || checkpoint.config.epochs != checkpoint.report.history.len()
        || checkpoint
            .report
            .history
            .iter()
            .enumerate()
            .any(|(index, metric)| metric.epoch != index + 1)
    {
        bail!("SFT checkpoint does not contain a complete contiguous epoch history");
    }
    if checkpoint.model.trained_steps > 0 && checkpoint.model.optimizer_step_count() == 0 {
        bail!("SFT checkpoint is missing the AdamW optimizer clock and cannot be resumed safely");
    }
    if additional_epochs == 0 || additional_epochs > 500 {
        bail!("additional_epochs must be between 1 and 500");
    }
    if !learning_rate.is_finite() || learning_rate <= 0.0 {
        bail!("learning_rate must be finite and > 0");
    }
    if !(1..=1024).contains(&batch_size) {
        bail!("batch_size must be between 1 and 1024");
    }
    if records.len() < 2
        || records
            .iter()
            .any(|record| record.instruction.trim().is_empty() || record.response.trim().is_empty())
    {
        bail!("Resume requires at least two non-empty instruction/response records");
    }
    if training_indices.is_empty() || validation_indices.is_empty() {
        bail!("SFT resume requires non-empty train and validation partitions");
    }
    let mut selected = std::collections::HashSet::new();
    for &index in training_indices.iter().chain(validation_indices.iter()) {
        if index >= records.len() || !selected.insert(index) {
            bail!("SFT resume split contains an invalid or repeated record index");
        }
    }
    if selected.len() != records.len() {
        bail!("SFT resume split must cover every record exactly once");
    }
    if checkpoint.config.d_model != checkpoint.model.config.d_model
        || checkpoint.config.n_heads != checkpoint.model.config.n_heads
        || checkpoint.config.n_layers != checkpoint.model.config.n_layers
        || checkpoint.config.max_seq_len != checkpoint.model.config.max_seq_len
        || checkpoint.config.ff_hidden_size != checkpoint.model.config.ff_hidden_size
        || checkpoint.config.seed != checkpoint.model.config.seed
        || checkpoint.config.use_rope != checkpoint.model.config.use_rope
    {
        bail!("SFT checkpoint configuration does not match its saved Transformer model");
    }

    let training_records: Vec<&InstructionRecord> = training_indices
        .iter()
        .map(|&index| &records[index])
        .collect();
    let validation_records: Vec<&InstructionRecord> = validation_indices
        .iter()
        .map(|&index| &records[index])
        .collect();
    let training_texts: Vec<String> = training_records
        .iter()
        .map(|record| format!("{} {}", instruction_prompt(record), record.response.trim()))
        .collect();
    let validation_texts: Vec<String> = validation_records
        .iter()
        .map(|record| format!("{} {}", instruction_prompt(record), record.response.trim()))
        .collect();
    if checkpoint.report.training_data_sha256.is_empty()
        || checkpoint.report.validation_data_sha256.is_empty()
        || sha256_documents(training_texts.iter().map(String::as_str))
            != checkpoint.report.training_data_sha256
        || sha256_documents(validation_texts.iter().map(String::as_str))
            != checkpoint.report.validation_data_sha256
    {
        bail!("SFT resume records do not match the original train/validation fingerprints");
    }

    let mut model = checkpoint.model.clone();
    model.validate_checkpoint_state()?;
    let training_refs: Vec<&InstructionRecord> = training_records.clone();
    let validation_refs: Vec<&InstructionRecord> = validation_records.clone();
    let mut training_sequences =
        make_instruction_sequences(&model.tokenizer, &training_refs, model.config.max_seq_len);
    let validation_sequences =
        make_instruction_sequences(&model.tokenizer, &validation_refs, model.config.max_seq_len);
    let training_targets = supervised_target_count(&training_sequences);
    let validation_targets = supervised_target_count(&validation_sequences);
    if training_sequences.is_empty() || validation_sequences.is_empty() {
        bail!("SFT resume split must produce train and validation response-token examples");
    }
    let total_steps = training_targets
        .checked_mul(additional_epochs)
        .ok_or_else(|| anyhow::anyhow!("SFT resume step count overflow"))?;
    if total_steps > 5_000_000 {
        bail!("SFT resume exceeds the 5,000,000 training-step safety limit");
    }
    let completed_epochs = checkpoint.report.history.len();
    let total_epochs = completed_epochs
        .checked_add(additional_epochs)
        .ok_or_else(|| anyhow::anyhow!("SFT total epoch count overflow"))?;
    if total_epochs > 500 {
        bail!("Resumed SFT job would exceed the 500 epoch safety limit");
    }

    let mut rng = StdRng::seed_from_u64(checkpoint.config.seed.wrapping_add(1));
    for _ in 0..completed_epochs {
        training_sequences.shuffle(&mut rng);
    }
    let mut report = checkpoint.report.clone();
    let initial_optimizer_updates = model.optimizer_step_count();
    for epoch in completed_epochs + 1..=total_epochs {
        training_sequences.shuffle(&mut rng);
        train_transformer_sequences_in_batches(
            &mut model,
            &training_sequences,
            batch_size,
            learning_rate,
        )?;
        let train_loss = mean_sequence_loss(&model, &training_sequences)?;
        let validation_loss = mean_sequence_loss(&model, &validation_sequences)?;
        report.history.push(TransformerEpochMetrics {
            epoch,
            train_loss,
            train_perplexity: train_loss.exp(),
            validation_loss,
            validation_perplexity: validation_loss.exp(),
        });
    }
    let memory_estimate = TransformerDecoderLanguageModel::estimate_training_memory(
        &model.config,
        model.tokenizer.vocab_size(),
        batch_size,
    )?;
    let mut config = checkpoint.config.clone();
    config.epochs = total_epochs;
    config.learning_rate = learning_rate;
    config.batch_size = batch_size;
    report.vocabulary_size = model.tokenizer.vocab_size();
    report.parameter_count = model.parameter_count();
    report.training_examples = training_targets;
    report.validation_documents = validation_records.len();
    report.validation_examples = validation_targets;
    report.validation_fraction = validation_records.len() as f64 / records.len() as f64;
    report.trained_steps = model.trained_steps;
    report.batch_size = batch_size;
    report.cpu_parallel_workers =
        TransformerDecoderLanguageModel::cpu_training_worker_count(batch_size);
    report.optimizer_updates = model.optimizer_step_count();
    report.estimated_persistent_model_bytes = memory_estimate.persistent_model_bytes;
    report.estimated_gradient_buffer_bytes = memory_estimate.gradient_buffer_bytes;
    report.estimated_activation_cache_bytes = memory_estimate.activation_cache_bytes;
    report.estimated_peak_training_bytes = memory_estimate.estimated_peak_training_bytes;
    debug_assert!(model.optimizer_step_count() > initial_optimizer_updates);
    Ok(TransformerCheckpoint {
        model,
        config,
        report,
    })
}

/// Continue training an existing pretrained Transformer on assistant-only
/// targets. The tokenizer and model weights are preserved; only training
/// records and validation records are consumed here, never the test split.
pub fn fine_tune_transformer_instruction_model_with_split(
    pretrained_model: &TransformerDecoderLanguageModel,
    records: &[InstructionRecord],
    training_indices: &[usize],
    validation_indices: &[usize],
    config: &TransformerTrainConfig,
) -> Result<(TransformerDecoderLanguageModel, TransformerTrainReport)> {
    if records.len() < 2
        || records
            .iter()
            .any(|record| record.instruction.trim().is_empty() || record.response.trim().is_empty())
    {
        bail!("Provide at least two non-empty instruction/response records");
    }
    if config.d_model != pretrained_model.config.d_model
        || config.n_heads != pretrained_model.config.n_heads
        || config.n_layers != pretrained_model.config.n_layers
        || config.max_seq_len != pretrained_model.config.max_seq_len
        || config.ff_hidden_size != pretrained_model.config.ff_hidden_size
        || config.use_rope != pretrained_model.config.use_rope
    {
        bail!("SFT architecture must match the pretrained checkpoint; tokenizer and dimensions are immutable");
    }
    if config.epochs == 0
        || config.epochs > 500
        || config.max_vocab < 8
        || !(1..=8).contains(&config.n_layers)
        || !(1..=1024).contains(&config.batch_size)
    {
        bail!("epochs must be 1..500, max_vocab >= 8, n_layers 1..8 and batch_size 1..1024");
    }
    if !config.learning_rate.is_finite() || config.learning_rate <= 0.0 {
        bail!("learning_rate must be finite and > 0");
    }
    if training_indices.is_empty() || validation_indices.is_empty() {
        bail!("Explicit SFT split requires non-empty train and validation partitions");
    }
    let mut selected = std::collections::HashSet::new();
    for &index in training_indices.iter().chain(validation_indices.iter()) {
        if index >= records.len() || !selected.insert(index) {
            bail!("Explicit SFT split contains an invalid or repeated record index");
        }
    }
    if selected.len() != records.len() {
        bail!("Explicit SFT split must cover every train/validation record exactly once");
    }

    let training_records: Vec<&InstructionRecord> = training_indices
        .iter()
        .map(|&index| &records[index])
        .collect();
    let validation_records: Vec<&InstructionRecord> = validation_indices
        .iter()
        .map(|&index| &records[index])
        .collect();
    let training_sequences = make_instruction_sequences(
        &pretrained_model.tokenizer,
        &training_records,
        config.max_seq_len,
    );
    let validation_sequences = make_instruction_sequences(
        &pretrained_model.tokenizer,
        &validation_records,
        config.max_seq_len,
    );
    let training_targets = supervised_target_count(&training_sequences);
    let validation_targets = supervised_target_count(&validation_sequences);
    if training_sequences.is_empty() || validation_sequences.is_empty() {
        bail!(
            "Each SFT train/validation record must produce at least one assistant response token"
        );
    }
    let total_steps = training_targets
        .checked_mul(config.epochs)
        .ok_or_else(|| anyhow::anyhow!("SFT training step count overflow"))?;
    if total_steps > 5_000_000 {
        bail!("SFT job exceeds the 5,000,000 training-step safety limit");
    }

    let mut model = pretrained_model.clone();
    let initial_steps = model.trained_steps;
    let mut shuffled_sequences = training_sequences.clone();
    let mut rng = StdRng::seed_from_u64(config.seed.wrapping_add(1));
    let mut history = Vec::with_capacity(config.epochs);
    let mut optimizer_updates = 0;
    let mut best_validation_loss = f64::INFINITY;
    let mut best_snapshot: Option<TransformerDecoderLanguageModel> = None;
    let mut best_optimizer_updates = 0usize;
    let mut stale_epochs = 0usize;
    for epoch in 1..=config.epochs {
        shuffled_sequences.shuffle(&mut rng);
        optimizer_updates += train_transformer_sequences_in_batches(
            &mut model,
            &shuffled_sequences,
            config.batch_size,
            config.learning_rate,
        )?;
        let train_loss = mean_sequence_loss(&model, &training_sequences)?;
        let validation_loss = mean_sequence_loss(&model, &validation_sequences)?;
        history.push(TransformerEpochMetrics {
            epoch,
            train_loss,
            train_perplexity: train_loss.exp(),
            validation_loss,
            validation_perplexity: validation_loss.exp(),
        });
        if validation_loss < best_validation_loss {
            best_validation_loss = validation_loss;
            stale_epochs = 0;
            if config.select_best_validation_checkpoint {
                best_snapshot = Some(model.clone());
                best_optimizer_updates = optimizer_updates;
            }
        } else {
            stale_epochs += 1;
            if config.early_stopping_patience > 0
                && stale_epochs >= config.early_stopping_patience
            {
                break;
            }
        }
    }
    let (best_epoch, best_validation_loss) = best_history_epoch(&history);
    let stopped_early = history.len() < config.epochs;
    let (model, optimizer_updates) = match best_snapshot {
        Some(snapshot) if config.select_best_validation_checkpoint => {
            (snapshot, best_optimizer_updates)
        }
        _ => (model, optimizer_updates),
    };
    let memory_estimate = TransformerDecoderLanguageModel::estimate_training_memory(
        &model.config,
        model.tokenizer.vocab_size(),
        config.batch_size,
    )?;
    let report = TransformerTrainReport {
        model_type: "hana_transformer_decoder".to_string(),
        architecture: format!(
            "{}_block_decoder_only_causal_multi_head_attention",
            config.n_layers
        ),
        task_type: "assistant_only_instruction_finetuning_from_pretrained".to_string(),
        tokenizer_type: "character_bpe_preserved_from_pretraining".to_string(),
        vocabulary_size: model.tokenizer.vocab_size(),
        parameter_count: model.parameter_count(),
        d_model: config.d_model,
        n_heads: config.n_heads,
        n_layers: config.n_layers,
        max_seq_len: config.max_seq_len,
        training_examples: training_targets,
        validation_documents: validation_records.len(),
        validation_examples: validation_targets,
        validation_fraction: validation_records.len() as f64 / records.len() as f64,
        trained_steps: model.trained_steps - initial_steps,
        training_data_sha256: sha256_documents(
            training_records
                .iter()
                .map(|record| format!("{} {}", instruction_prompt(record), record.response.trim()))
                .collect::<Vec<_>>()
                .iter()
                .map(String::as_str),
        ),
        validation_data_sha256: sha256_documents(
            validation_records
                .iter()
                .map(|record| format!("{} {}", instruction_prompt(record), record.response.trim()))
                .collect::<Vec<_>>()
                .iter()
                .map(String::as_str),
        ),
        batch_size: config.batch_size,
        cpu_parallel_workers: TransformerDecoderLanguageModel::cpu_training_worker_count(
            config.batch_size,
        ),
        optimizer_updates,
        estimated_persistent_model_bytes: memory_estimate.persistent_model_bytes,
        estimated_gradient_buffer_bytes: memory_estimate.gradient_buffer_bytes,
        estimated_activation_cache_bytes: memory_estimate.activation_cache_bytes,
        estimated_peak_training_bytes: memory_estimate.estimated_peak_training_bytes,
        best_epoch,
        best_validation_loss,
        stopped_early,
        history,
    };
    Ok((model, report))
}

/// Evaluate assistant-response token loss on held-out instruction records.
/// This routine performs no optimizer or parameter updates.
pub fn evaluate_transformer_instruction_model(
    model: &TransformerDecoderLanguageModel,
    records: &[InstructionRecord],
) -> Result<(f64, f64, usize)> {
    if records.is_empty()
        || records
            .iter()
            .any(|record| record.instruction.trim().is_empty() || record.response.trim().is_empty())
    {
        bail!("Held-out SFT evaluation requires non-empty instruction/response records");
    }
    let references: Vec<&InstructionRecord> = records.iter().collect();
    let examples =
        make_instruction_examples(&model.tokenizer, &references, model.config.max_seq_len);
    if examples.is_empty() {
        bail!("Held-out SFT records do not produce assistant response tokens");
    }
    let loss = mean_transformer_loss(model, &examples)?;
    Ok((loss, loss.exp(), examples.len()))
}

fn make_instruction_examples(
    tokenizer: &Tokenizer,
    records: &[&InstructionRecord],
    max_seq_len: usize,
) -> Vec<TransformerExample> {
    let mut examples = Vec::new();
    for record in records {
        let prompt = instruction_prompt(record);
        let prefix = tokenizer.encode(&format!("{prompt} "));
        let full = tokenizer.encode(&format!("{prompt} {}", record.response.trim()));
        // encode() wraps a sequence in BOS/EOS. Exclude the prefix EOS; all
        // targets from this offset onward belong to the assistant response,
        // including the final EOS marker.
        let response_start = prefix.len().saturating_sub(1);
        for target_index in response_start..full.len() {
            if target_index == 0 {
                continue;
            }
            let start = target_index.saturating_sub(max_seq_len);
            examples.push(TransformerExample {
                context: full[start..target_index].to_vec(),
                target: full[target_index],
            });
        }
    }
    examples
}

/// Build full prompt+response sequences for batched sequence training.
/// Each item is `(tokens, first_target_index)`; sequence training computes
/// one forward/backward pass per sequence and supervises every response
/// position from `first_target_index` onward. Sequences longer than
/// `max_seq_len` are split into consecutive windows; the first token of a
/// continuation window is context only, mirroring the per-token trainer.
fn make_instruction_sequences(
    tokenizer: &Tokenizer,
    records: &[&InstructionRecord],
    max_seq_len: usize,
) -> Vec<(Vec<usize>, usize)> {
    let mut sequences = Vec::new();
    if max_seq_len == 0 {
        return sequences;
    }
    for record in records {
        let prompt = instruction_prompt(record);
        let prefix = tokenizer.encode(&format!("{prompt} "));
        let full = tokenizer.encode(&format!("{prompt} {}", record.response.trim()));
        let response_start = prefix.len().saturating_sub(1);
        let mut start = 0usize;
        while start < full.len() {
            let end = (start + max_seq_len).min(full.len());
            let first_target_global = response_start.max(start + 1);
            if first_target_global < end {
                sequences.push((
                    full[start..end].to_vec(),
                    first_target_global - start,
                ));
            }
            if end == full.len() {
                break;
            }
            start = end;
        }
    }
    sequences
}

/// Chunk pretraining documents into fixed-window sequences. Every next
/// token inside a window is supervised (`first_target_index = 1`); the
/// first token of a continuation window is context only.
fn make_document_sequences(
    tokenizer: &Tokenizer,
    documents: &[&str],
    max_seq_len: usize,
) -> Vec<(Vec<usize>, usize)> {
    let mut sequences = Vec::new();
    if max_seq_len == 0 {
        return sequences;
    }
    for document in documents {
        let full = tokenizer.encode(document);
        let mut start = 0usize;
        while start < full.len() {
            let end = (start + max_seq_len).min(full.len());
            if end - start >= 2 {
                sequences.push((full[start..end].to_vec(), 1));
            }
            if end == full.len() {
                break;
            }
            start = end;
        }
    }
    sequences
}

fn supervised_target_count(sequences: &[(Vec<usize>, usize)]) -> usize {
    sequences
        .iter()
        .map(|(ids, first)| ids.len().saturating_sub((*first).max(1)))
        .sum()
}

fn mean_sequence_loss(
    model: &TransformerDecoderLanguageModel,
    sequences: &[(Vec<usize>, usize)],
) -> Result<f64> {
    // Loss evaluation is forward-only and embarrassingly parallel; doing it
    // on one thread was the remaining per-epoch bottleneck after sequence
    // training (full-corpus train-loss pass every epoch).
    let results: Vec<(f64, usize)> = sequences
        .par_iter()
        .map(|(ids, first)| model.supervised_sequence_loss(ids, *first))
        .collect::<Result<Vec<_>>>()?;
    let mut total = 0.0;
    let mut count = 0usize;
    for (sum, n) in results {
        total += sum;
        count += n;
    }
    if count == 0 {
        bail!("Cannot evaluate sequence loss without supervised targets");
    }
    Ok(total / count as f64)
}

fn train_transformer_sequences_in_batches(
    model: &mut TransformerDecoderLanguageModel,
    sequences: &[(Vec<usize>, usize)],
    batch_size: usize,
    learning_rate: f64,
) -> Result<usize> {
    if !(1..=1024).contains(&batch_size) {
        bail!("Transformer batch_size must be between 1 and 1024");
    }
    let mut updates = 0;
    for chunk in sequences.chunks(batch_size) {
        model.train_sequences_batch(chunk, learning_rate)?;
        updates += 1;
    }
    Ok(updates)
}

fn make_transformer_examples(
    tokenizer: &Tokenizer,
    documents: &[&str],
    max_seq_len: usize,
) -> Vec<TransformerExample> {
    let mut examples = Vec::new();
    for document in documents {
        let encoded = tokenizer.encode(document);
        for target_index in 1..encoded.len() {
            let start = target_index.saturating_sub(max_seq_len);
            examples.push(TransformerExample {
                context: encoded[start..target_index].to_vec(),
                target: encoded[target_index],
            });
        }
    }
    examples
}

fn mean_transformer_loss(
    model: &TransformerDecoderLanguageModel,
    examples: &[TransformerExample],
) -> Result<f64> {
    if examples.is_empty() {
        bail!("Cannot evaluate Transformer loss without examples");
    }
    let total_loss: f64 = examples
        .par_iter()
        .map(|example| model.loss(&example.context, example.target))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .sum();
    Ok(total_loss / examples.len() as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn training_reduces_corpus_next_token_loss() {
        let texts = vec![
            "hana hoc ai va hana hoc rust".to_string(),
            "hana hoc ai va hana hoc rust".to_string(),
            "hana hoc ai va lap trinh".to_string(),
            "hana hoc rust va lap trinh".to_string(),
            "mo hinh hoc tu du lieu".to_string(),
        ];
        let config = LanguageTrainConfig {
            epochs: 35,
            learning_rate: 0.08,
            hidden_size: 16,
            max_vocab: 256,
            seed: 3,
        };
        let (_model, report) = train_language_model(&texts, &config).unwrap();
        let first = report.history.first().unwrap().mean_loss;
        let last = report.history.last().unwrap().mean_loss;
        assert!(last < first, "expected loss to decrease: {first} -> {last}");
        assert_eq!(report.trained_steps, report.training_pairs * config.epochs);
        assert!(report.validation_documents > 0);
        assert!(report.validation_pairs > 0);
        assert!(report.history.iter().all(|item| {
            item.validation_loss.is_some_and(f64::is_finite)
                && item.validation_perplexity.is_some_and(f64::is_finite)
        }));
    }

    #[test]
    fn validation_documents_do_not_leak_into_training_vocabulary() {
        let mut indices = vec![0usize, 1];
        let mut split_rng = StdRng::seed_from_u64(4);
        indices.shuffle(&mut split_rng);
        let mut texts = vec![String::new(), String::new()];
        texts[indices[0]] = "common validationonlytoken words".to_string();
        texts[indices[1]] = "common training words".to_string();
        let config = LanguageTrainConfig {
            epochs: 2,
            learning_rate: 0.05,
            hidden_size: 8,
            max_vocab: 32,
            seed: 4,
        };
        let (model, report) = train_language_model(&texts, &config).unwrap();
        assert_eq!(report.validation_documents, 1);
        assert_eq!(report.validation_pairs, 4);
        assert!(!model
            .tokenizer
            .tokens
            .iter()
            .any(|token| token == "validationonlytoken"));
        assert_eq!(model.tokenizer.encode("validationonlytoken")[1], 1);
    }

    #[test]
    fn training_requires_two_documents_for_document_level_validation() {
        let error = train_language_model(
            &["one document only".to_string()],
            &LanguageTrainConfig::default(),
        )
        .unwrap_err();
        assert!(error
            .to_string()
            .contains("at least two non-empty documents"));
    }

    #[test]
    fn checkpoint_roundtrip_rebuilds_tokenizer_index() {
        let texts = vec![
            "hana hoc ai".to_string(),
            "hana hoc rust".to_string(),
            "mo hinh hoc".to_string(),
        ];
        let config = LanguageTrainConfig {
            epochs: 2,
            learning_rate: 0.05,
            hidden_size: 8,
            max_vocab: 32,
            seed: 11,
        };
        let (model, report) = train_language_model(&texts, &config).unwrap();
        let checkpoint = LanguageCheckpoint {
            model,
            config,
            report,
        };
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("language.json");
        std::fs::write(&path, b"previous incomplete checkpoint").unwrap();
        checkpoint.save(&path).unwrap();
        let loaded = LanguageCheckpoint::load(&path).unwrap();
        assert_eq!(
            loaded.model.tokenizer.encode("hana hoc ai"),
            checkpoint.model.tokenizer.encode("hana hoc ai")
        );
        assert!(loaded.model.generate("hana", 3, 0.8, 1).is_ok());
    }

    #[test]
    fn transformer_training_reports_held_out_metrics_and_checkpoint_roundtrips() {
        let texts = vec![
            "hana hoc ai va lap trinh".to_string(),
            "hana hoc rust va he thong".to_string(),
            "mo hinh ngon ngu tu du lieu".to_string(),
            "attention giup mo hinh hoc ngu canh".to_string(),
            "lap trinh rust voi hana".to_string(),
        ];
        let config = TransformerTrainConfig {
            epochs: 3,
            learning_rate: 0.003,
            d_model: 8,
            n_heads: 2,
            n_layers: 2,
            max_seq_len: 8,
            ff_hidden_size: 16,
            max_vocab: 256,
            batch_size: 2,
            seed: 17,
            use_rope: false,
            early_stopping_patience: 0,
            select_best_validation_checkpoint: false,
        };
        let (model, report) = train_transformer_language_model(&texts, &config).unwrap();
        assert!(model.tokenizer.encode("hana hoc").contains(&4));
        assert_eq!(report.tokenizer_type, "character_bpe");
        assert_eq!(
            report.architecture,
            "2_block_decoder_only_causal_multi_head_attention"
        );
        assert_eq!(report.n_layers, 2);
        assert!(report.validation_examples > 0);
        assert!(report.training_examples > 0);
        // Sequence training: one AdamW update per batch of full sequences,
        // while training_examples counts supervised target tokens.
        assert_eq!(report.optimizer_updates, model.optimizer_step_count());
        assert!(report.optimizer_updates > 0);
        assert!(report.optimizer_updates <= report.training_examples * config.epochs);
        assert_eq!(
            report.cpu_parallel_workers,
            TransformerDecoderLanguageModel::cpu_training_worker_count(config.batch_size)
        );
        assert!(report.estimated_peak_training_bytes > report.estimated_persistent_model_bytes);
        assert!(report.estimated_gradient_buffer_bytes > 0);
        assert!(report.estimated_activation_cache_bytes > 0);
        assert!(report.history.iter().all(|item| {
            item.train_loss.is_finite()
                && item.validation_loss.is_finite()
                && item.train_perplexity.is_finite()
                && item.validation_perplexity.is_finite()
        }));
        let checkpoint = TransformerCheckpoint {
            model,
            config,
            report,
        };
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("transformer.json");
        std::fs::write(&path, b"previous incomplete checkpoint").unwrap();
        checkpoint.save(&path).unwrap();
        let loaded = TransformerCheckpoint::load(&path).unwrap();
        assert_eq!(loaded.model.trained_steps, checkpoint.model.trained_steps);
        assert_eq!(
            loaded.model.parameter_count(),
            checkpoint.model.parameter_count()
        );
        assert!(loaded.model.generate("hana", 3, 0.8, 1).is_ok());
        let files: Vec<_> = std::fs::read_dir(temp.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert_eq!(
            files.len(),
            1,
            "temporary checkpoint file was not cleaned up"
        );
        assert_eq!(files[0], "transformer.json");
    }

    #[test]
    fn instruction_examples_supervise_only_assistant_response_tokens() {
        let records = vec![
            InstructionRecord {
                instruction: "Bạn là ai?".to_string(),
                input: String::new(),
                response: "Tôi là Hana.".to_string(),
            },
            InstructionRecord {
                instruction: "Bạn làm gì?".to_string(),
                input: "Trong dự án AI".to_string(),
                response: "Tôi xử lý dữ liệu.".to_string(),
            },
        ];
        let corpus: Vec<String> = records
            .iter()
            .map(|record| format!("{} {}", instruction_prompt(record), record.response))
            .collect();
        let tokenizer = Tokenizer::fit_bpe(corpus.iter().map(String::as_str), 256).unwrap();
        let examples = make_instruction_examples(&tokenizer, &[&records[0]], 256);
        let response_ids = tokenizer.encode(&records[0].response);
        let targets: Vec<usize> = examples.iter().map(|example| example.target).collect();
        assert_eq!(targets, response_ids[1..]);
        assert!(examples.iter().all(|example| !example.context.is_empty()));
        assert!(examples
            .iter()
            .any(|example| { tokenizer.decode(&example.context).contains("Người dùng") }));
    }

    #[test]
    fn instruction_training_creates_a_separate_assistant_only_checkpoint_report() {
        let records = vec![
            InstructionRecord {
                instruction: "Chào Hana".into(),
                input: String::new(),
                response: "Xin chào bạn".into(),
            },
            InstructionRecord {
                instruction: "Bạn tên gì".into(),
                input: String::new(),
                response: "Tôi tên Hana".into(),
            },
            InstructionRecord {
                instruction: "Bạn làm gì".into(),
                input: String::new(),
                response: "Tôi học từ dữ liệu".into(),
            },
            InstructionRecord {
                instruction: "Giải thích AI".into(),
                input: String::new(),
                response: "AI là trí tuệ nhân tạo".into(),
            },
            InstructionRecord {
                instruction: "Giải thích Rust".into(),
                input: String::new(),
                response: "Rust là ngôn ngữ lập trình".into(),
            },
        ];
        let config = TransformerTrainConfig {
            epochs: 2,
            learning_rate: 0.003,
            d_model: 8,
            n_heads: 2,
            n_layers: 1,
            max_seq_len: 64,
            ff_hidden_size: 16,
            max_vocab: 256,
            batch_size: 4,
            seed: 91,
            use_rope: false,
            early_stopping_patience: 0,
            select_best_validation_checkpoint: false,
        };
        let (model, report) = train_transformer_instruction_model(&records, &config).unwrap();
        assert_eq!(report.task_type, "assistant_only_instruction_finetuning");
        assert_eq!(report.validation_documents, 1);
        assert!(report.training_examples > 0 && report.validation_examples > 0);
        // Sequence training: one AdamW update per batch of full sequences,
        // while trained_steps still counts supervised response tokens.
        assert_eq!(report.optimizer_updates, model.optimizer_step_count());
        assert!(report.optimizer_updates > 0);
        assert!(report.optimizer_updates <= report.training_examples * config.epochs);
        assert_eq!(
            report.trained_steps,
            report.training_examples * config.epochs
        );
        assert_eq!(model.trained_steps, report.trained_steps);
        assert!(report
            .history
            .iter()
            .all(|item| item.train_loss.is_finite() && item.validation_loss.is_finite()));
        let bundle = TransformerCheckpoint {
            model,
            config,
            report,
        };
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("assistant_only.json");
        bundle.save(&path).unwrap();
        let loaded = TransformerCheckpoint::load(&path).unwrap();
        assert_eq!(
            loaded.report.task_type,
            "assistant_only_instruction_finetuning"
        );
    }

    #[test]
    fn transformer_checkpoint_safetensors_roundtrip_preserves_parameters() {
        let records = vec![
            InstructionRecord {
                instruction: "Chào Hana".into(),
                input: String::new(),
                response: "Xin chào bạn".into(),
            },
            InstructionRecord {
                instruction: "Bạn tên gì".into(),
                input: String::new(),
                response: "Tôi tên Hana".into(),
            },
            InstructionRecord {
                instruction: "Bạn làm gì".into(),
                input: String::new(),
                response: "Tôi học từ dữ liệu".into(),
            },
        ];
        let config = TransformerTrainConfig {
            epochs: 2,
            learning_rate: 0.003,
            d_model: 8,
            n_heads: 2,
            n_layers: 1,
            max_seq_len: 48,
            ff_hidden_size: 16,
            max_vocab: 256,
            batch_size: 2,
            seed: 5,
            early_stopping_patience: 0,
            select_best_validation_checkpoint: false,
            use_rope: true,
        };
        let (model, report) =
            train_transformer_instruction_model(&records, &config).unwrap();
        let checkpoint = TransformerCheckpoint {
            model,
            config,
            report,
        };
        let temp = tempfile::tempdir().unwrap();
        let st_path = temp.path().join("roundtrip.safetensors");
        checkpoint.save_safetensors(&st_path).unwrap();
        let loaded = TransformerCheckpoint::load(&st_path).unwrap();
        assert_eq!(loaded.model.parameters, checkpoint.model.parameters);
        assert_eq!(loaded.model.trained_steps, checkpoint.model.trained_steps);
        assert_eq!(loaded.report.best_epoch, checkpoint.report.best_epoch);
        assert!(loaded.model.config.use_rope);
        // JSON path still works through the same load() dispatcher.
        let json_path = temp.path().join("roundtrip.json");
        checkpoint.save(&json_path).unwrap();
        let from_json = TransformerCheckpoint::load(&json_path).unwrap();
        assert_eq!(from_json.model.parameters, checkpoint.model.parameters);
    }

    #[test]
    fn instruction_jsonl_parser_rejects_missing_response_and_bad_json() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("bad.jsonl");
        std::fs::write(&path, "{\"instruction\":\"hello\",\"response\":\"\"}\n").unwrap();
        assert!(read_instruction_jsonl(&path)
            .unwrap_err()
            .to_string()
            .contains("empty response"));
        std::fs::write(&path, "{not-json}\n").unwrap();
        assert!(read_instruction_jsonl(&path)
            .unwrap_err()
            .to_string()
            .contains("line 1"));
    }

    #[test]
    fn instruction_jsonl_parser_accepts_utf8_bom_and_optional_input() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("valid.jsonl");
        std::fs::write(
            &path,
            "\u{feff}{\"instruction\":\"Chào\",\"response\":\"Xin chào\"}\n{\"instruction\":\"Bạn tên gì?\",\"input\":\"\",\"response\":\"Hana\"}\n",
        )
        .unwrap();
        let records = read_instruction_jsonl(&path).unwrap();
        assert_eq!(records.len(), 2);
        assert_eq!(records[0].instruction, "Chào");
        assert_eq!(records[0].input, "");
    }

    #[test]
    fn instruction_jsonl_partition_reader_accepts_single_validation_record() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("validation.jsonl");
        std::fs::write(
            &path,
            "{\"instruction\":\"Kiểm tra\",\"response\":\"Đã kiểm tra\"}\n",
        )
        .unwrap();

        assert!(read_instruction_jsonl(&path).is_err());
        let records = read_instruction_jsonl_partition(&path).unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].instruction, "Kiểm tra");
    }

    #[test]
    fn transformer_checkpoint_loader_rejects_truncated_parameter_vectors() {
        let texts = vec![
            "hana hoc ai va lap trinh".to_string(),
            "hana hoc rust va he thong".to_string(),
            "mo hinh ngon ngu tu du lieu".to_string(),
        ];
        let config = TransformerTrainConfig {
            epochs: 1,
            learning_rate: 0.003,
            d_model: 8,
            n_heads: 2,
            n_layers: 1,
            max_seq_len: 8,
            ff_hidden_size: 16,
            max_vocab: 256,
            batch_size: 1,
            seed: 29,
            use_rope: false,
            early_stopping_patience: 0,
            select_best_validation_checkpoint: false,
        };
        let (model, report) = train_transformer_language_model(&texts, &config).unwrap();
        let mut value = serde_json::to_value(TransformerCheckpoint {
            model,
            config,
            report,
        })
        .unwrap();
        value["model"]["parameters"].as_array_mut().unwrap().pop();

        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("malformed_transformer.json");
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        let error = TransformerCheckpoint::load(&path).unwrap_err();
        assert!(error.to_string().contains("parameter count mismatch"));
    }

    #[test]
    fn legacy_single_block_checkpoint_without_n_layers_fields_still_loads() {
        let texts = vec![
            "hana hoc ai va lap trinh".to_string(),
            "hana hoc rust va he thong".to_string(),
            "mo hinh ngon ngu tu du lieu".to_string(),
        ];
        let config = TransformerTrainConfig {
            epochs: 1,
            learning_rate: 0.003,
            d_model: 8,
            n_heads: 2,
            n_layers: 1,
            max_seq_len: 8,
            ff_hidden_size: 16,
            max_vocab: 256,
            batch_size: 1,
            seed: 31,
            use_rope: false,
            early_stopping_patience: 0,
            select_best_validation_checkpoint: false,
        };
        let (model, report) = train_transformer_language_model(&texts, &config).unwrap();
        let mut value = serde_json::to_value(TransformerCheckpoint {
            model,
            config,
            report,
        })
        .unwrap();
        value["model"]["config"]
            .as_object_mut()
            .unwrap()
            .remove("n_layers");
        value["config"].as_object_mut().unwrap().remove("n_layers");
        value["config"]
            .as_object_mut()
            .unwrap()
            .remove("batch_size");
        value["report"].as_object_mut().unwrap().remove("n_layers");
        value["report"]
            .as_object_mut()
            .unwrap()
            .remove("batch_size");
        value["report"]
            .as_object_mut()
            .unwrap()
            .remove("cpu_parallel_workers");
        value["report"]
            .as_object_mut()
            .unwrap()
            .remove("optimizer_updates");
        for field in [
            "estimated_persistent_model_bytes",
            "estimated_gradient_buffer_bytes",
            "estimated_activation_cache_bytes",
            "estimated_peak_training_bytes",
        ] {
            value["report"].as_object_mut().unwrap().remove(field);
        }
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("legacy_single_block.json");
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        let loaded = TransformerCheckpoint::load(&path).unwrap();
        assert_eq!(loaded.model.config.n_layers, 1);
        assert_eq!(loaded.config.n_layers, 1);
        assert_eq!(loaded.config.batch_size, 1);
        assert_eq!(loaded.report.batch_size, 1);
        assert_eq!(loaded.report.cpu_parallel_workers, 0);
        assert_eq!(loaded.report.optimizer_updates, 0);
        assert_eq!(loaded.report.estimated_peak_training_bytes, 0);
        assert!(loaded.model.parameter_count() > 0);
        assert!(loaded.model.generate("hana", 2, 0.8, 5).is_ok());
    }

    #[test]
    fn explicit_pretraining_split_and_sft_continue_from_same_random_initialized_model() {
        let config = TransformerTrainConfig {
            epochs: 1,
            learning_rate: 0.002,
            d_model: 8,
            n_heads: 2,
            n_layers: 1,
            max_seq_len: 24,
            ff_hidden_size: 16,
            max_vocab: 256,
            batch_size: 1,
            seed: 73,
            use_rope: false,
            early_stopping_patience: 0,
            select_best_validation_checkpoint: false,
        };
        let training = vec![
            "Giáo dục giúp con người tiếp nhận kiến thức và phát triển kỹ năng trong suốt cuộc đời.".to_string(),
            "Khoa học nghiên cứu thế giới tự nhiên bằng quan sát, giả thuyết và thực nghiệm.".to_string(),
        ];
        let validation = vec![
            "Công nghệ tạo ra công cụ mới để giải quyết vấn đề trong đời sống và sản xuất."
                .to_string(),
        ];
        let test = vec![
            "Toán học nghiên cứu cấu trúc, số lượng, không gian và các quy luật trừu tượng."
                .to_string(),
        ];
        let (pretrained, pretrain_report) =
            train_transformer_language_model_with_split(&training, &validation, &config).unwrap();
        assert_eq!(pretrain_report.validation_documents, 1);
        assert!(pretrain_report.validation_examples > 0);
        let (test_loss, test_perplexity, test_examples) =
            evaluate_transformer_language_model(&pretrained, &test).unwrap();
        assert!(test_loss.is_finite() && test_perplexity.is_finite());
        assert!(test_examples > 0);

        let records = vec![
            InstructionRecord {
                instruction: "Giải thích giáo dục".into(),
                input: String::new(),
                response: "Giáo dục là quá trình học tập và phát triển năng lực.".into(),
            },
            InstructionRecord {
                instruction: "Giải thích khoa học".into(),
                input: String::new(),
                response: "Khoa học dựa trên quan sát và kiểm chứng.".into(),
            },
            InstructionRecord {
                instruction: "Giải thích công nghệ".into(),
                input: String::new(),
                response: "Công nghệ ứng dụng tri thức để tạo ra giải pháp.".into(),
            },
        ];
        let original_vocab_size = pretrained.tokenizer.vocab_size();
        let original_steps = pretrained.trained_steps;
        let (fine_tuned, sft_report) = fine_tune_transformer_instruction_model_with_split(
            &pretrained,
            &records,
            &[0, 1],
            &[2],
            &config,
        )
        .unwrap();
        assert_eq!(fine_tuned.tokenizer.vocab_size(), original_vocab_size);
        assert!(fine_tuned.trained_steps > original_steps);
        assert_eq!(
            sft_report.task_type,
            "assistant_only_instruction_finetuning_from_pretrained"
        );
        assert!(!sft_report.training_data_sha256.is_empty());
        assert!(!sft_report.validation_data_sha256.is_empty());
        assert!(sft_report.training_examples > 0 && sft_report.validation_examples > 0);

        let steps_before_test = fine_tuned.trained_steps;
        let (sft_test_loss, sft_test_perplexity, sft_test_examples) =
            evaluate_transformer_instruction_model(&fine_tuned, &records[0..1]).unwrap();
        assert!(sft_test_loss.is_finite() && sft_test_perplexity.is_finite());
        assert!(sft_test_examples > 0);
        assert_eq!(
            fine_tuned.trained_steps, steps_before_test,
            "test evaluation must not update weights"
        );
    }

    #[test]
    fn instruction_sft_resume_matches_uninterrupted_training_and_rejects_changed_data() {
        let records = vec![
            InstructionRecord {
                instruction: "Chào Hana".into(),
                input: String::new(),
                response: "Xin chào bạn".into(),
            },
            InstructionRecord {
                instruction: "Bạn tên gì".into(),
                input: String::new(),
                response: "Tôi tên Hana".into(),
            },
            InstructionRecord {
                instruction: "Bạn làm gì".into(),
                input: String::new(),
                response: "Tôi học từ dữ liệu".into(),
            },
            InstructionRecord {
                instruction: "Giải thích AI".into(),
                input: String::new(),
                response: "AI là trí tuệ nhân tạo".into(),
            },
        ];
        let train_indices = [0, 1, 2];
        let validation_indices = [3];
        let config = TransformerTrainConfig {
            epochs: 2,
            learning_rate: 0.003,
            d_model: 8,
            n_heads: 2,
            n_layers: 1,
            max_seq_len: 48,
            ff_hidden_size: 16,
            max_vocab: 256,
            batch_size: 2,
            seed: 117,
            use_rope: false,
            early_stopping_patience: 0,
            select_best_validation_checkpoint: false,
        };
        let (uninterrupted_model, uninterrupted_report) =
            train_transformer_instruction_model_with_split(
                &records,
                &train_indices,
                &validation_indices,
                &config,
            )
            .unwrap();
        let mut first_config = config.clone();
        first_config.epochs = 1;
        let (first_model, first_report) = train_transformer_instruction_model_with_split(
            &records,
            &train_indices,
            &validation_indices,
            &first_config,
        )
        .unwrap();
        assert!(!first_report.training_data_sha256.is_empty());
        assert!(!first_report.validation_data_sha256.is_empty());
        let first_checkpoint = TransformerCheckpoint {
            model: first_model,
            config: first_config,
            report: first_report,
        };
        let temp = tempfile::tempdir().unwrap();
        let checkpoint_path = temp.path().join("sft_resume.json");
        first_checkpoint.save(&checkpoint_path).unwrap();
        let loaded = TransformerCheckpoint::load(&checkpoint_path).unwrap();
        let resumed = resume_transformer_instruction_model_with_split(
            &loaded,
            &records,
            &train_indices,
            &validation_indices,
            1,
            config.learning_rate,
            config.batch_size,
        )
        .unwrap();
        let max_delta = resumed
            .model
            .parameters
            .iter()
            .zip(&uninterrupted_model.parameters)
            .map(|(left, right)| (left - right).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_delta < 1e-12,
            "resumed SFT differs from uninterrupted training by {max_delta}"
        );
        assert_eq!(
            resumed.model.trained_steps,
            uninterrupted_model.trained_steps
        );
        assert_eq!(
            resumed.model.optimizer_step_count(),
            uninterrupted_model.optimizer_step_count()
        );
        assert_eq!(resumed.report.history.len(), 2);
        assert_eq!(
            resumed.report.optimizer_updates,
            uninterrupted_report.optimizer_updates
        );

        let mut changed_records = records.clone();
        changed_records[0].response.push_str(" đã thay đổi");
        let error = resume_transformer_instruction_model_with_split(
            &loaded,
            &changed_records,
            &train_indices,
            &validation_indices,
            1,
            config.learning_rate,
            config.batch_size,
        )
        .unwrap_err();
        assert!(error.to_string().contains("fingerprints"));
    }

    #[test]
    fn instruction_training_returns_best_validation_snapshot_and_stops_early() {
        let records = vec![
            InstructionRecord {
                instruction: "Chào Hana".into(),
                input: String::new(),
                response: "Xin chào bạn".into(),
            },
            InstructionRecord {
                instruction: "Bạn tên gì".into(),
                input: String::new(),
                response: "Tôi tên Hana".into(),
            },
            InstructionRecord {
                instruction: "Bạn làm gì".into(),
                input: String::new(),
                response: "Tôi học từ dữ liệu".into(),
            },
            InstructionRecord {
                instruction: "Giải thích AI".into(),
                input: String::new(),
                response: "AI là trí tuệ nhân tạo".into(),
            },
        ];
        let config = TransformerTrainConfig {
            epochs: 30,
            learning_rate: 0.01,
            d_model: 8,
            n_heads: 2,
            n_layers: 1,
            max_seq_len: 48,
            ff_hidden_size: 16,
            max_vocab: 256,
            batch_size: 2,
            seed: 117,
            use_rope: false,
            early_stopping_patience: 2,
            select_best_validation_checkpoint: true,
        };
        let (model, report) = train_transformer_instruction_model_with_split(
            &records,
            &[0, 1, 2],
            &[3],
            &config,
        )
        .unwrap();
        assert!(report.best_epoch >= 1 && report.best_epoch <= report.history.len());
        let min_val = report
            .history
            .iter()
            .map(|m| m.validation_loss)
            .fold(f64::INFINITY, f64::min);
        assert!((report.best_validation_loss - min_val).abs() < 1e-12);
        assert!(
            (report.history[report.best_epoch - 1].validation_loss
                - report.best_validation_loss)
                .abs()
                < 1e-12
        );
        if report.stopped_early {
            assert_eq!(report.history.len(), report.best_epoch + 2);
        }
        // The returned model must be exactly the best epoch's snapshot:
        // retraining for precisely that many epochs reproduces it bit-for-bit.
        let mut exact_config = config.clone();
        exact_config.epochs = report.best_epoch;
        exact_config.early_stopping_patience = 0;
        exact_config.select_best_validation_checkpoint = false;
        let (exact_model, _) =
            train_transformer_instruction_model_with_split(&records, &[0, 1, 2], &[3], &exact_config)
                .unwrap();
        let max_delta = model
            .parameters
            .iter()
            .zip(&exact_model.parameters)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_delta < 1e-12,
            "best snapshot differs from retrain at best epoch by {max_delta}"
        );
        assert_eq!(model.trained_steps, exact_model.trained_steps);
        assert_eq!(report.optimizer_updates, model.optimizer_step_count());
    }

    #[test]
    fn transformer_resume_matches_uninterrupted_training_after_checkpoint_roundtrip() {
        let training = vec![
            "Hana hoc ngon ngu tu du lieu tieng Viet.".to_string(),
            "Mo hinh Transformer du doan token tiep theo.".to_string(),
            "Du lieu huan luyen duoc tach rieng theo tai lieu.".to_string(),
        ];
        let validation = vec![
            "Tap validation chi dung de danh gia mo hinh.".to_string(),
            "Checkpoint luu trong so va trang thai AdamW.".to_string(),
        ];
        let config = TransformerTrainConfig {
            epochs: 2,
            learning_rate: 0.003,
            d_model: 8,
            n_heads: 2,
            n_layers: 1,
            max_seq_len: 8,
            ff_hidden_size: 16,
            max_vocab: 256,
            batch_size: 2,
            seed: 73,
            use_rope: false,
            early_stopping_patience: 0,
            select_best_validation_checkpoint: false,
        };
        let (uninterrupted_model, uninterrupted_report) =
            train_transformer_language_model_with_split(&training, &validation, &config).unwrap();

        let mut first_stage_config = config.clone();
        first_stage_config.epochs = 1;
        let (first_model, first_report) = train_transformer_language_model_with_split(
            &training,
            &validation,
            &first_stage_config,
        )
        .unwrap();
        let checkpoint = TransformerCheckpoint {
            model: first_model,
            config: first_stage_config,
            report: first_report,
        };
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("resume.json");
        checkpoint.save(&path).unwrap();
        let loaded = TransformerCheckpoint::load(&path).unwrap();
        let resumed = resume_transformer_language_model_with_split(
            &loaded,
            &training,
            &validation,
            1,
            config.learning_rate,
            config.batch_size,
        )
        .unwrap();

        let max_parameter_delta = resumed
            .model
            .parameters
            .iter()
            .zip(&uninterrupted_model.parameters)
            .map(|(left, right)| (left - right).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_parameter_delta < 1e-12,
            "resumed parameters diverged from uninterrupted training: max delta={max_parameter_delta}"
        );
        assert_eq!(
            resumed.model.trained_steps,
            uninterrupted_model.trained_steps
        );
        assert_eq!(
            resumed.model.optimizer_step_count(),
            uninterrupted_model.optimizer_step_count()
        );
        assert_eq!(resumed.report.history.len(), 2);
        assert_eq!(resumed.report.history[1].epoch, 2);
        assert_eq!(
            resumed.report.optimizer_updates,
            uninterrupted_report.optimizer_updates
        );
        assert_eq!(
            resumed.report.training_data_sha256,
            uninterrupted_report.training_data_sha256
        );
        assert_eq!(
            resumed.report.validation_data_sha256,
            uninterrupted_report.validation_data_sha256
        );
        assert_eq!(
            resumed.model.optimizer_step_count(),
            resumed.report.optimizer_updates
        );
        assert_eq!(resumed.config.epochs, 2);

        let mut wrong_training_split = training.clone();
        wrong_training_split[0].push_str(" changed");
        let error = resume_transformer_language_model_with_split(
            &loaded,
            &wrong_training_split,
            &validation,
            1,
            config.learning_rate,
            config.batch_size,
        )
        .unwrap_err();
        assert!(error.to_string().contains("fingerprints"));
    }
}

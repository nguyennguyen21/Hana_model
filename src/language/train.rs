use anyhow::{bail, Result};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};
use std::path::Path;

use crate::language::{
    NeuralBigramLanguageModel, Tokenizer, TransformerConfig, TransformerDecoderLanguageModel,
};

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
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(path, serde_json::to_vec_pretty(self)?)?;
        Ok(())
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
    pub seed: u64,
}

fn default_transformer_layers() -> usize {
    1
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
            seed: 42,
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
    pub history: Vec<TransformerEpochMetrics>,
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
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(path, serde_json::to_vec_pretty(self)?)?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self> {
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
    {
        bail!("epochs must be 1..500, max_vocab must be >= 8 and n_layers must be 1..8");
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
    {
        bail!("epochs must be 1..500, max_vocab must be >= 8 and n_layers must be 1..8");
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
    };
    // Transformer training uses character-level BPE so Vietnamese UTF-8
    // characters can be composed into frequent subword units. The legacy
    // bigram trainer intentionally keeps its whitespace tokenizer.
    let tokenizer = Tokenizer::fit_bpe(training_texts.iter().copied(), config.max_vocab)?;
    let mut model = TransformerDecoderLanguageModel::init(tokenizer, transformer_config)?;
    let mut training_examples =
        make_transformer_examples(&model.tokenizer, &training_texts, config.max_seq_len);
    let validation_examples =
        make_transformer_examples(&model.tokenizer, &validation_texts, config.max_seq_len);
    if training_examples.is_empty() || validation_examples.is_empty() {
        bail!("Each Transformer train/validation document must contain at least one token");
    }
    let total_steps = training_examples
        .len()
        .checked_mul(config.epochs)
        .ok_or_else(|| anyhow::anyhow!("Transformer training step count overflow"))?;
    if total_steps > 5_000_000 {
        bail!("Transformer job exceeds the 5,000,000 training-step safety limit; reduce epochs or corpus size");
    }
    let mut rng = StdRng::seed_from_u64(config.seed.wrapping_add(1));
    let mut history = Vec::with_capacity(config.epochs);
    for epoch in 1..=config.epochs {
        training_examples.shuffle(&mut rng);
        for example in &training_examples {
            model.train_example(&example.context, example.target, config.learning_rate)?;
        }
        let train_loss = mean_transformer_loss(&model, &training_examples)?;
        let validation_loss = mean_transformer_loss(&model, &validation_examples)?;
        history.push(TransformerEpochMetrics {
            epoch,
            train_loss,
            train_perplexity: train_loss.exp(),
            validation_loss,
            validation_perplexity: validation_loss.exp(),
        });
    }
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
        training_examples: training_examples.len(),
        validation_documents: validation_texts.len(),
        validation_examples: validation_examples.len(),
        validation_fraction: validation_texts.len() as f64
            / (training_texts.len() + validation_texts.len()) as f64,
        trained_steps: model.trained_steps,
        history,
    };
    Ok((model, report))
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
    if records.len() < 2 {
        bail!(
            "Instruction JSONL must contain at least two valid records for train/validation split"
        );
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
    {
        bail!(
            "epochs must be 1..500, max_vocab must be >= {} and n_layers must be 1..8",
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
    };
    let mut model = TransformerDecoderLanguageModel::init(tokenizer, transformer_config)?;
    let training_examples =
        make_instruction_examples(&model.tokenizer, &training_records, config.max_seq_len);
    let validation_examples =
        make_instruction_examples(&model.tokenizer, &validation_records, config.max_seq_len);
    if training_examples.is_empty() || validation_examples.is_empty() {
        bail!("Each train/validation record must produce at least one assistant response token");
    }
    let total_steps = training_examples
        .len()
        .checked_mul(config.epochs)
        .ok_or_else(|| anyhow::anyhow!("Instruction training step count overflow"))?;
    if total_steps > 5_000_000 {
        bail!("Instruction job exceeds the 5,000,000 training-step safety limit");
    }
    let mut examples = training_examples.clone();
    let mut rng = StdRng::seed_from_u64(config.seed.wrapping_add(1));
    let mut history = Vec::with_capacity(config.epochs);
    for epoch in 1..=config.epochs {
        examples.shuffle(&mut rng);
        for example in &examples {
            model.train_example(&example.context, example.target, config.learning_rate)?;
        }
        let train_loss = mean_transformer_loss(&model, &training_examples)?;
        let validation_loss = mean_transformer_loss(&model, &validation_examples)?;
        history.push(TransformerEpochMetrics {
            epoch,
            train_loss,
            train_perplexity: train_loss.exp(),
            validation_loss,
            validation_perplexity: validation_loss.exp(),
        });
    }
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
        training_examples: training_examples.len(),
        validation_documents: validation_records.len(),
        validation_examples: validation_examples.len(),
        validation_fraction: validation_records.len() as f64 / records.len() as f64,
        trained_steps: model.trained_steps,
        history,
    };
    Ok((model, report))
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
    {
        bail!("SFT architecture must match the pretrained checkpoint; tokenizer and dimensions are immutable");
    }
    if config.epochs == 0
        || config.epochs > 500
        || config.max_vocab < 8
        || !(1..=8).contains(&config.n_layers)
    {
        bail!("epochs must be 1..500, max_vocab must be >= 8 and n_layers must be 1..8");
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
    let training_examples = make_instruction_examples(
        &pretrained_model.tokenizer,
        &training_records,
        config.max_seq_len,
    );
    let validation_examples = make_instruction_examples(
        &pretrained_model.tokenizer,
        &validation_records,
        config.max_seq_len,
    );
    if training_examples.is_empty() || validation_examples.is_empty() {
        bail!(
            "Each SFT train/validation record must produce at least one assistant response token"
        );
    }
    let total_steps = training_examples
        .len()
        .checked_mul(config.epochs)
        .ok_or_else(|| anyhow::anyhow!("SFT training step count overflow"))?;
    if total_steps > 5_000_000 {
        bail!("SFT job exceeds the 5,000,000 training-step safety limit");
    }

    let mut model = pretrained_model.clone();
    let initial_steps = model.trained_steps;
    let mut shuffled_examples = training_examples.clone();
    let mut rng = StdRng::seed_from_u64(config.seed.wrapping_add(1));
    let mut history = Vec::with_capacity(config.epochs);
    for epoch in 1..=config.epochs {
        shuffled_examples.shuffle(&mut rng);
        for example in &shuffled_examples {
            model.train_example(&example.context, example.target, config.learning_rate)?;
        }
        let train_loss = mean_transformer_loss(&model, &training_examples)?;
        let validation_loss = mean_transformer_loss(&model, &validation_examples)?;
        history.push(TransformerEpochMetrics {
            epoch,
            train_loss,
            train_perplexity: train_loss.exp(),
            validation_loss,
            validation_perplexity: validation_loss.exp(),
        });
    }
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
        training_examples: training_examples.len(),
        validation_documents: validation_records.len(),
        validation_examples: validation_examples.len(),
        validation_fraction: validation_records.len() as f64 / records.len() as f64,
        trained_steps: model.trained_steps - initial_steps,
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
    let mut total_loss = 0.0;
    for example in examples {
        total_loss += model.loss(&example.context, example.target)?;
    }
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
            max_vocab: 64,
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
            seed: 17,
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
        checkpoint.save(&path).unwrap();
        let loaded = TransformerCheckpoint::load(&path).unwrap();
        assert_eq!(loaded.model.trained_steps, checkpoint.model.trained_steps);
        assert_eq!(
            loaded.model.parameter_count(),
            checkpoint.model.parameter_count()
        );
        assert!(loaded.model.generate("hana", 3, 0.8, 1).is_ok());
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
            seed: 91,
        };
        let (model, report) = train_transformer_instruction_model(&records, &config).unwrap();
        assert_eq!(report.task_type, "assistant_only_instruction_finetuning");
        assert_eq!(report.validation_documents, 1);
        assert!(report.training_examples > 0 && report.validation_examples > 0);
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
            seed: 29,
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
            seed: 31,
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
        value["report"].as_object_mut().unwrap().remove("n_layers");
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("legacy_single_block.json");
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        let loaded = TransformerCheckpoint::load(&path).unwrap();
        assert_eq!(loaded.model.config.n_layers, 1);
        assert_eq!(loaded.config.n_layers, 1);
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
            seed: 73,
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
}

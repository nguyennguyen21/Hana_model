//! A small stacked decoder-only Transformer with explicit manual backpropagation.
//!
//! This educational causal language model supports 1-8 independent decoder
//! blocks. It is trained from random initialization and has no pretrained weights.

use anyhow::{bail, Result};
use rand::distributions::{Distribution, WeightedIndex};
use rand::rngs::StdRng;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};

use crate::language::tokenizer::Tokenizer;
use crate::utils::sample_standard_normal;

const LAYER_NORM_EPSILON: f64 = 1e-5;
const GRADIENT_CLIP_NORM: f64 = 1.0;
const ADAM_BETA1: f64 = 0.9;
const ADAM_BETA2: f64 = 0.999;
const ADAM_EPSILON: f64 = 1e-8;
const ADAM_WEIGHT_DECAY: f64 = 0.01;
const MAX_CPU_TRAINING_WORKERS: usize = 4;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransformerConfig {
    pub d_model: usize,
    pub n_heads: usize,
    #[serde(default = "default_transformer_layers")]
    pub n_layers: usize,
    pub max_seq_len: usize,
    pub ff_hidden_size: usize,
    pub seed: u64,
    /// Apply rotary position embeddings (RoPE) to queries/keys. Default
    /// `false` keeps the learned absolute position embeddings and remains
    /// compatible with checkpoints written before this field existed.
    #[serde(default)]
    pub use_rope: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransformerMemoryEstimate {
    pub parameter_count: usize,
    pub cpu_parallel_workers: usize,
    pub persistent_model_bytes: usize,
    pub gradient_buffer_bytes: usize,
    pub activation_cache_bytes: usize,
    pub estimated_peak_training_bytes: usize,
}

fn default_transformer_layers() -> usize {
    1
}

impl Default for TransformerConfig {
    fn default() -> Self {
        Self {
            d_model: 32,
            n_heads: 4,
            n_layers: 1,
            max_seq_len: 64,
            ff_hidden_size: 128,
            seed: 42,
            use_rope: false,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Span {
    start: usize,
    len: usize,
}

impl Span {
    fn allocate(cursor: &mut usize, len: usize) -> Self {
        let span = Self {
            start: *cursor,
            len,
        };
        *cursor += len;
        span
    }
}

#[derive(Debug, Clone)]
struct ParameterLayout {
    token_embeddings: Span,
    position_embeddings: Span,
    blocks: Vec<DecoderBlockLayout>,
    language_head_weights: Span,
    language_head_bias: Span,
    parameter_count: usize,
}

#[derive(Debug, Clone)]
struct DecoderBlockLayout {
    query_weights: Span,
    query_bias: Span,
    key_weights: Span,
    key_bias: Span,
    value_weights: Span,
    value_bias: Span,
    attention_output_weights: Span,
    attention_output_bias: Span,
    norm1_gamma: Span,
    norm1_beta: Span,
    ff1_weights: Span,
    ff1_bias: Span,
    ff2_weights: Span,
    ff2_bias: Span,
    norm2_gamma: Span,
    norm2_beta: Span,
}

impl ParameterLayout {
    fn new(vocab: usize, config: &TransformerConfig) -> Self {
        let d = config.d_model;
        let f = config.ff_hidden_size;
        let mut cursor = 0;
        let token_embeddings = Span::allocate(&mut cursor, vocab * d);
        let position_embeddings = Span::allocate(&mut cursor, config.max_seq_len * d);
        let mut blocks = Vec::with_capacity(config.n_layers);
        for _ in 0..config.n_layers {
            blocks.push(DecoderBlockLayout {
                query_weights: Span::allocate(&mut cursor, d * d),
                query_bias: Span::allocate(&mut cursor, d),
                key_weights: Span::allocate(&mut cursor, d * d),
                key_bias: Span::allocate(&mut cursor, d),
                value_weights: Span::allocate(&mut cursor, d * d),
                value_bias: Span::allocate(&mut cursor, d),
                attention_output_weights: Span::allocate(&mut cursor, d * d),
                attention_output_bias: Span::allocate(&mut cursor, d),
                norm1_gamma: Span::allocate(&mut cursor, d),
                norm1_beta: Span::allocate(&mut cursor, d),
                ff1_weights: Span::allocate(&mut cursor, d * f),
                ff1_bias: Span::allocate(&mut cursor, f),
                ff2_weights: Span::allocate(&mut cursor, f * d),
                ff2_bias: Span::allocate(&mut cursor, d),
                norm2_gamma: Span::allocate(&mut cursor, d),
                norm2_beta: Span::allocate(&mut cursor, d),
            });
        }
        let language_head_weights = Span::allocate(&mut cursor, d * vocab);
        let language_head_bias = Span::allocate(&mut cursor, vocab);
        Self {
            token_embeddings,
            position_embeddings,
            blocks,
            language_head_weights,
            language_head_bias,
            parameter_count: cursor,
        }
    }

    fn decayed_spans(&self) -> Vec<Span> {
        let mut spans = vec![self.token_embeddings, self.position_embeddings];
        for block in &self.blocks {
            spans.extend([
                block.query_weights,
                block.key_weights,
                block.value_weights,
                block.attention_output_weights,
                block.ff1_weights,
                block.ff2_weights,
            ]);
        }
        spans.push(self.language_head_weights);
        spans
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransformerDecoderLanguageModel {
    pub tokenizer: Tokenizer,
    pub config: TransformerConfig,
    /// All trainable tensors are stored in one contiguous parameter vector.
    pub parameters: Vec<f64>,
    #[serde(default)]
    first_moment: Vec<f64>,
    #[serde(default)]
    second_moment: Vec<f64>,
    pub trained_steps: usize,
    #[serde(default)]
    optimizer_step: usize,
}

struct DecoderBlockCache {
    input_states: Vec<Vec<f64>>,
    queries: Vec<Vec<f64>>,
    keys: Vec<Vec<f64>>,
    values: Vec<Vec<f64>>,
    attention_weights: Vec<Vec<Vec<f64>>>,
    attention_contexts: Vec<Vec<f64>>,
    norm1_xhat: Vec<Vec<f64>>,
    norm1_inverse_std: Vec<f64>,
    norm1: Vec<Vec<f64>>,
    ff1_pre_activation: Vec<Vec<f64>>,
    ff1_hidden: Vec<Vec<f64>>,
    norm2_xhat: Vec<Vec<f64>>,
    norm2_inverse_std: Vec<f64>,
}

struct ForwardCache {
    input_ids: Vec<usize>,
    block_caches: Vec<DecoderBlockCache>,
    final_states: Vec<Vec<f64>>,
    probabilities: Vec<f64>,
}

impl TransformerDecoderLanguageModel {
    /// Estimate parameter and training memory before allocating model tensors.
    /// The estimate includes f64 weights, both AdamW moments, gradient buffers,
    /// and conservative per-worker forward/backward activation caches.
    pub fn estimate_training_memory(
        config: &TransformerConfig,
        vocab_size: usize,
        batch_size: usize,
    ) -> Result<TransformerMemoryEstimate> {
        if vocab_size < 4
            || config.d_model == 0
            || config.n_heads == 0
            || config.n_layers == 0
            || config.n_layers > 8
            || config.d_model % config.n_heads != 0
            || config.max_seq_len < 2
            || config.ff_hidden_size == 0
            || config.d_model > 256
            || config.n_heads > 16
            || config.max_seq_len > 512
            || !(1..=1024).contains(&batch_size)
        {
            bail!("Cannot estimate memory for an invalid Transformer configuration or batch_size");
        }

        let d = config.d_model as u128;
        let f = config.ff_hidden_size as u128;
        let vocab = vocab_size as u128;
        let sequence = config.max_seq_len as u128;
        let layers = config.n_layers as u128;
        let parameter_count =
            2 * vocab * d + sequence * d + layers * (4 * d * d + 2 * d * f + 9 * d + f) + vocab;
        let cpu_parallel_workers = Self::cpu_training_worker_count(batch_size) as u128;
        let parameter_bytes = parameter_count * std::mem::size_of::<f64>() as u128;
        let persistent_model_bytes = parameter_bytes * 3;
        let gradient_vectors = if cpu_parallel_workers == 1 {
            2
        } else {
            1 + 2 * cpu_parallel_workers
        };
        let gradient_buffer_bytes = parameter_bytes * gradient_vectors;
        let activation_values_per_layer =
            sequence * (16 * d + 2 * f) + sequence * sequence * config.n_heads as u128;
        let activation_cache_per_worker =
            layers * activation_values_per_layer * std::mem::size_of::<f64>() as u128
                + vocab * std::mem::size_of::<f64>() as u128;
        let activation_cache_bytes = activation_cache_per_worker * cpu_parallel_workers;
        let estimated_peak_training_bytes =
            persistent_model_bytes + gradient_buffer_bytes + activation_cache_bytes;
        let to_usize = |value: u128, field: &str| {
            usize::try_from(value)
                .map_err(|_| anyhow::anyhow!("Transformer memory estimate overflow in {field}"))
        };

        Ok(TransformerMemoryEstimate {
            parameter_count: to_usize(parameter_count, "parameter_count")?,
            cpu_parallel_workers: cpu_parallel_workers as usize,
            persistent_model_bytes: to_usize(persistent_model_bytes, "persistent_model_bytes")?,
            gradient_buffer_bytes: to_usize(gradient_buffer_bytes, "gradient_buffer_bytes")?,
            activation_cache_bytes: to_usize(activation_cache_bytes, "activation_cache_bytes")?,
            estimated_peak_training_bytes: to_usize(
                estimated_peak_training_bytes,
                "estimated_peak_training_bytes",
            )?,
        })
    }

    /// Maximum number of CPU workers used to accumulate one mini-batch.
    pub fn cpu_training_worker_count(batch_size: usize) -> usize {
        if batch_size == 0 {
            return 0;
        }
        std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .min(MAX_CPU_TRAINING_WORKERS)
            .min(batch_size)
    }

    pub fn init(tokenizer: Tokenizer, config: TransformerConfig) -> Result<Self> {
        let vocab = tokenizer.vocab_size();
        if vocab < 4 {
            bail!("Transformer language model needs a vocabulary >= 4");
        }
        if config.d_model == 0
            || config.n_heads == 0
            || config.n_layers == 0
            || config.n_layers > 8
            || config.d_model % config.n_heads != 0
            || config.max_seq_len < 2
            || config.ff_hidden_size == 0
        {
            bail!("Require d_model > 0, n_heads > 0 dividing d_model, n_layers 1..8, max_seq_len >= 2 and ff_hidden_size > 0");
        }
        if config.d_model > 256 || config.n_heads > 16 || config.max_seq_len > 512 {
            bail!("Transformer limits: d_model <= 256, n_heads <= 16, max_seq_len <= 512");
        }
        let layout = ParameterLayout::new(vocab, &config);
        if layout.parameter_count > 5_000_000 {
            bail!("Transformer parameter count exceeds the 5,000,000 parameter safety limit");
        }

        let mut parameters = vec![0.0; layout.parameter_count];
        let mut rng = StdRng::seed_from_u64(config.seed);
        for index in layout.token_embeddings.start
            ..layout.token_embeddings.start + layout.token_embeddings.len
        {
            parameters[index] = sample_standard_normal(&mut rng) * 0.02;
        }
        for index in layout.position_embeddings.start
            ..layout.position_embeddings.start + layout.position_embeddings.len
        {
            parameters[index] = sample_standard_normal(&mut rng) * 0.02;
        }
        for block in &layout.blocks {
            initialize_linear(
                &mut parameters,
                block.query_weights,
                config.d_model,
                config.d_model,
                &mut rng,
            );
            initialize_linear(
                &mut parameters,
                block.key_weights,
                config.d_model,
                config.d_model,
                &mut rng,
            );
            initialize_linear(
                &mut parameters,
                block.value_weights,
                config.d_model,
                config.d_model,
                &mut rng,
            );
            initialize_linear(
                &mut parameters,
                block.attention_output_weights,
                config.d_model,
                config.d_model,
                &mut rng,
            );
            initialize_linear(
                &mut parameters,
                block.ff1_weights,
                config.d_model,
                config.ff_hidden_size,
                &mut rng,
            );
            initialize_linear(
                &mut parameters,
                block.ff2_weights,
                config.ff_hidden_size,
                config.d_model,
                &mut rng,
            );
            parameters[block.norm1_gamma.start..block.norm1_gamma.start + config.d_model].fill(1.0);
            parameters[block.norm2_gamma.start..block.norm2_gamma.start + config.d_model].fill(1.0);
        }
        initialize_linear(
            &mut parameters,
            layout.language_head_weights,
            config.d_model,
            vocab,
            &mut rng,
        );
        Ok(Self {
            tokenizer,
            config,
            first_moment: vec![0.0; layout.parameter_count],
            second_moment: vec![0.0; layout.parameter_count],
            parameters,
            trained_steps: 0,
            optimizer_step: 0,
        })
    }

    fn layout(&self) -> ParameterLayout {
        ParameterLayout::new(self.tokenizer.vocab_size(), &self.config)
    }

    pub fn parameter_count(&self) -> usize {
        self.parameters.len()
    }

    /// Number of AdamW optimizer updates applied to this model.
    pub fn optimizer_step_count(&self) -> usize {
        self.optimizer_step
    }

    /// Rebuild a model from externally stored tensors (e.g. safetensors),
    /// validating shapes/finiteness exactly like checkpoint JSON loading.
    pub fn from_parts(
        tokenizer: Tokenizer,
        config: TransformerConfig,
        parameters: Vec<f64>,
        first_moment: Vec<f64>,
        second_moment: Vec<f64>,
        trained_steps: usize,
        optimizer_step: usize,
    ) -> Result<Self> {
        let mut model = Self {
            tokenizer,
            config,
            first_moment,
            second_moment,
            parameters,
            trained_steps,
            optimizer_step,
        };
        model.validate_checkpoint_state()?;
        Ok(model)
    }

    /// Read-only access to AdamW moment vectors for binary serialization.
    pub(crate) fn optimizer_moments(&self) -> (&[f64], &[f64]) {
        (&self.first_moment, &self.second_moment)
    }

    pub(crate) fn validate_optimizer_state(&mut self) -> Result<()> {
        let expected = self.parameters.len();
        if self.first_moment.is_empty() && self.second_moment.is_empty() {
            self.first_moment = vec![0.0; expected];
            self.second_moment = vec![0.0; expected];
        }
        if self.first_moment.len() != expected || self.second_moment.len() != expected {
            bail!("Transformer checkpoint optimizer state does not match its parameter count");
        }
        Ok(())
    }

    /// Validate checkpoint tensors before any inference or training operation.
    /// A malformed parameter vector would otherwise panic when a span is indexed.
    pub(crate) fn validate_checkpoint_state(&mut self) -> Result<()> {
        if self.config.d_model == 0
            || self.config.n_heads == 0
            || self.config.n_layers == 0
            || self.config.n_layers > 8
            || self.config.d_model % self.config.n_heads != 0
            || self.config.max_seq_len < 2
            || self.config.ff_hidden_size == 0
            || self.config.d_model > 256
            || self.config.n_heads > 16
            || self.config.max_seq_len > 512
        {
            bail!("Transformer checkpoint contains an invalid model configuration");
        }
        let layout = self.layout();
        if self.parameters.len() != layout.parameter_count {
            bail!(
                "Transformer checkpoint parameter count mismatch: expected {}, found {}",
                layout.parameter_count,
                self.parameters.len()
            );
        }
        if self.parameters.iter().any(|value| !value.is_finite()) {
            bail!("Transformer checkpoint contains non-finite parameters");
        }
        self.validate_optimizer_state()?;
        if self
            .first_moment
            .iter()
            .chain(self.second_moment.iter())
            .any(|value| !value.is_finite())
        {
            bail!("Transformer checkpoint contains non-finite optimizer state");
        }
        Ok(())
    }

    fn forward(&self, input_ids: &[usize]) -> Result<ForwardCache> {
        if input_ids.is_empty() || input_ids.len() > self.config.max_seq_len {
            bail!(
                "Input context length must be between 1 and max_seq_len ({})",
                self.config.max_seq_len
            );
        }
        if input_ids
            .iter()
            .any(|&id| id >= self.tokenizer.vocab_size())
        {
            bail!("Input token id is outside the vocabulary");
        }
        let layout = self.layout();
        let d = self.config.d_model;
        let heads = self.config.n_heads;
        let head_dim = d / heads;
        let seq_len = input_ids.len();
        let mut states = vec![vec![0.0; d]; seq_len];
        for (position, &token_id) in input_ids.iter().enumerate() {
            for dim in 0..d {
                states[position][dim] = self.parameters
                    [layout.token_embeddings.start + token_id * d + dim]
                    + self.parameters[layout.position_embeddings.start + position * d + dim];
            }
        }

        let mut block_caches = Vec::with_capacity(layout.blocks.len());
        for block in &layout.blocks {
            let input_states = states.clone();
            let mut queries: Vec<Vec<f64>> = input_states
                .iter()
                .map(|row| {
                    linear_forward(
                        &self.parameters,
                        block.query_weights,
                        block.query_bias,
                        row,
                        d,
                        d,
                    )
                })
                .collect();
            let mut keys: Vec<Vec<f64>> = input_states
                .iter()
                .map(|row| {
                    linear_forward(
                        &self.parameters,
                        block.key_weights,
                        block.key_bias,
                        row,
                        d,
                        d,
                    )
                })
                .collect();
            let values: Vec<Vec<f64>> = input_states
                .iter()
                .map(|row| {
                    linear_forward(
                        &self.parameters,
                        block.value_weights,
                        block.value_bias,
                        row,
                        d,
                        d,
                    )
                })
                .collect();
            if self.config.use_rope {
                apply_rope(&mut queries, head_dim, false);
                apply_rope(&mut keys, head_dim, false);
            }
            let mut attention_weights = vec![vec![vec![0.0; seq_len]; heads]; seq_len];
            let mut attention_contexts = vec![vec![0.0; d]; seq_len];
            let scale = (head_dim as f64).sqrt();
            for query_pos in 0..seq_len {
                for head in 0..heads {
                    let start = head * head_dim;
                    let scores: Vec<f64> = (0..=query_pos)
                        .map(|key_pos| {
                            (0..head_dim)
                                .map(|offset| {
                                    queries[query_pos][start + offset]
                                        * keys[key_pos][start + offset]
                                })
                                .sum::<f64>()
                                / scale
                        })
                        .collect();
                    let probabilities = softmax(&scores)?;
                    attention_weights[query_pos][head][..=query_pos]
                        .copy_from_slice(&probabilities);
                    for offset in 0..head_dim {
                        attention_contexts[query_pos][start + offset] = (0..=query_pos)
                            .map(|key_pos| probabilities[key_pos] * values[key_pos][start + offset])
                            .sum();
                    }
                }
            }
            let mut norm1 = Vec::with_capacity(seq_len);
            let mut norm1_xhat = Vec::with_capacity(seq_len);
            let mut norm1_inverse_std = Vec::with_capacity(seq_len);
            let mut ff1_pre_activation = Vec::with_capacity(seq_len);
            let mut ff1_hidden = Vec::with_capacity(seq_len);
            let mut norm2_xhat = Vec::with_capacity(seq_len);
            let mut norm2_inverse_std = Vec::with_capacity(seq_len);
            states = Vec::with_capacity(seq_len);
            for position in 0..seq_len {
                let attention_output = linear_forward(
                    &self.parameters,
                    block.attention_output_weights,
                    block.attention_output_bias,
                    &attention_contexts[position],
                    d,
                    d,
                );
                let residual1: Vec<f64> = input_states[position]
                    .iter()
                    .zip(attention_output)
                    .map(|(a, b)| a + b)
                    .collect();
                let (n1, xhat1, inv1) = layer_norm(
                    &residual1,
                    &self.parameters[block.norm1_gamma.start..block.norm1_gamma.start + d],
                    &self.parameters[block.norm1_beta.start..block.norm1_beta.start + d],
                );
                let pre = linear_forward(
                    &self.parameters,
                    block.ff1_weights,
                    block.ff1_bias,
                    &n1,
                    d,
                    self.config.ff_hidden_size,
                );
                let hidden: Vec<f64> = pre.iter().map(|value| value.max(0.0)).collect();
                let ff2 = linear_forward(
                    &self.parameters,
                    block.ff2_weights,
                    block.ff2_bias,
                    &hidden,
                    self.config.ff_hidden_size,
                    d,
                );
                let residual2: Vec<f64> = n1.iter().zip(ff2).map(|(a, b)| a + b).collect();
                let (n2, xhat2, inv2) = layer_norm(
                    &residual2,
                    &self.parameters[block.norm2_gamma.start..block.norm2_gamma.start + d],
                    &self.parameters[block.norm2_beta.start..block.norm2_beta.start + d],
                );
                states.push(n2.clone());
                norm1.push(n1);
                norm1_xhat.push(xhat1);
                norm1_inverse_std.push(inv1);
                ff1_pre_activation.push(pre);
                ff1_hidden.push(hidden);
                norm2_xhat.push(xhat2);
                norm2_inverse_std.push(inv2);
            }
            block_caches.push(DecoderBlockCache {
                input_states,
                queries,
                keys,
                values,
                attention_weights,
                attention_contexts,
                norm1_xhat,
                norm1_inverse_std,
                norm1,
                ff1_pre_activation,
                ff1_hidden,
                norm2_xhat,
                norm2_inverse_std,
            });
        }
        let final_states = states;
        let logits = linear_forward(
            &self.parameters,
            layout.language_head_weights,
            layout.language_head_bias,
            &final_states[seq_len - 1],
            d,
            self.tokenizer.vocab_size(),
        );
        let probabilities = softmax(&logits)?;
        Ok(ForwardCache {
            input_ids: input_ids.to_vec(),
            block_caches,
            final_states,
            probabilities,
        })
    }

    pub fn next_token_probabilities(&self, input_ids: &[usize]) -> Result<Vec<f64>> {
        Ok(self.forward(input_ids)?.probabilities)
    }

    pub fn loss(&self, input_ids: &[usize], target_id: usize) -> Result<f64> {
        if target_id >= self.tokenizer.vocab_size() {
            bail!("Target token id is outside the vocabulary");
        }
        let cache = self.forward(input_ids)?;
        Ok(-cache.probabilities[target_id].max(1e-12).ln())
    }

    /// Backpropagate per-position gradients through every decoder block and
    /// return gradients with respect to the block-stack input (embeddings).
    /// Shared by the single-target and sequence training paths.
    fn backward_through_blocks(
        &self,
        cache: &ForwardCache,
        layout: &ParameterLayout,
        mut grad_states: Vec<Vec<f64>>,
        gradients: &mut Vec<f64>,
    ) -> Vec<Vec<f64>> {
        let d = self.config.d_model;
        let f = self.config.ff_hidden_size;
        let heads = self.config.n_heads;
        let head_dim = d / heads;
        let seq_len = cache.input_ids.len();
        for (block, block_cache) in layout.blocks.iter().zip(&cache.block_caches).rev() {
            let mut grad_input_states = vec![vec![0.0; d]; seq_len];
            let mut grad_attention_contexts = vec![vec![0.0; d]; seq_len];

            for position in 0..seq_len {
                let grad_residual2 = layer_norm_backward(
                    &grad_states[position],
                    &block_cache.norm2_xhat[position],
                    block_cache.norm2_inverse_std[position],
                    &self.parameters[block.norm2_gamma.start..block.norm2_gamma.start + d],
                    gradients,
                    block.norm2_gamma,
                    block.norm2_beta,
                );
                let mut grad_norm1 = grad_residual2.clone();
                for hidden in 0..f {
                    let mut grad_hidden = 0.0;
                    for output in 0..d {
                        let index = block.ff2_weights.start + hidden * d + output;
                        gradients[index] +=
                            block_cache.ff1_hidden[position][hidden] * grad_residual2[output];
                        grad_hidden += self.parameters[index] * grad_residual2[output];
                    }
                    let grad_pre = if block_cache.ff1_pre_activation[position][hidden] > 0.0 {
                        grad_hidden
                    } else {
                        0.0
                    };
                    gradients[block.ff1_bias.start + hidden] += grad_pre;
                    for input in 0..d {
                        let index = block.ff1_weights.start + input * f + hidden;
                        gradients[index] += block_cache.norm1[position][input] * grad_pre;
                        grad_norm1[input] += self.parameters[index] * grad_pre;
                    }
                }
                for output in 0..d {
                    gradients[block.ff2_bias.start + output] += grad_residual2[output];
                }
                let grad_residual1 = layer_norm_backward(
                    &grad_norm1,
                    &block_cache.norm1_xhat[position],
                    block_cache.norm1_inverse_std[position],
                    &self.parameters[block.norm1_gamma.start..block.norm1_gamma.start + d],
                    gradients,
                    block.norm1_gamma,
                    block.norm1_beta,
                );
                for input in 0..d {
                    for output in 0..d {
                        let index = block.attention_output_weights.start + input * d + output;
                        gradients[index] += block_cache.attention_contexts[position][input]
                            * grad_residual1[output];
                        grad_attention_contexts[position][input] +=
                            self.parameters[index] * grad_residual1[output];
                    }
                    grad_input_states[position][input] += grad_residual1[input];
                }
                for output in 0..d {
                    gradients[block.attention_output_bias.start + output] += grad_residual1[output];
                }
            }

            let scale = (head_dim as f64).sqrt();
            let mut grad_queries = vec![vec![0.0; d]; seq_len];
            let mut grad_keys = vec![vec![0.0; d]; seq_len];
            let mut grad_values = vec![vec![0.0; d]; seq_len];
            for query_pos in 0..seq_len {
                for head in 0..heads {
                    let start = head * head_dim;
                    let mut grad_attention_weights = vec![0.0; query_pos + 1];
                    for key_pos in 0..=query_pos {
                        for offset in 0..head_dim {
                            grad_attention_weights[key_pos] += grad_attention_contexts[query_pos]
                                [start + offset]
                                * block_cache.values[key_pos][start + offset];
                            grad_values[key_pos][start + offset] += block_cache.attention_weights
                                [query_pos][head][key_pos]
                                * grad_attention_contexts[query_pos][start + offset];
                        }
                    }
                    let weighted_gradient: f64 = (0..=query_pos)
                        .map(|key_pos| {
                            block_cache.attention_weights[query_pos][head][key_pos]
                                * grad_attention_weights[key_pos]
                        })
                        .sum();
                    for key_pos in 0..=query_pos {
                        let grad_score = block_cache.attention_weights[query_pos][head][key_pos]
                            * (grad_attention_weights[key_pos] - weighted_gradient);
                        for offset in 0..head_dim {
                            grad_queries[query_pos][start + offset] +=
                                grad_score * block_cache.keys[key_pos][start + offset] / scale;
                            grad_keys[key_pos][start + offset] +=
                                grad_score * block_cache.queries[query_pos][start + offset] / scale;
                        }
                    }
                }
            }

            if self.config.use_rope {
                apply_rope(&mut grad_queries, head_dim, true);
                apply_rope(&mut grad_keys, head_dim, true);
            }
            for position in 0..seq_len {
                for input in 0..d {
                    for output in 0..d {
                        let q_index = block.query_weights.start + input * d + output;
                        let k_index = block.key_weights.start + input * d + output;
                        let v_index = block.value_weights.start + input * d + output;
                        gradients[q_index] += block_cache.input_states[position][input]
                            * grad_queries[position][output];
                        gradients[k_index] +=
                            block_cache.input_states[position][input] * grad_keys[position][output];
                        gradients[v_index] += block_cache.input_states[position][input]
                            * grad_values[position][output];
                        grad_input_states[position][input] += self.parameters[q_index]
                            * grad_queries[position][output]
                            + self.parameters[k_index] * grad_keys[position][output]
                            + self.parameters[v_index] * grad_values[position][output];
                    }
                }
                for output in 0..d {
                    gradients[block.query_bias.start + output] += grad_queries[position][output];
                    gradients[block.key_bias.start + output] += grad_keys[position][output];
                    gradients[block.value_bias.start + output] += grad_values[position][output];
                }
            }
            grad_states = grad_input_states;
        }
        grad_states
    }

    fn loss_and_gradient(&self, input_ids: &[usize], target_id: usize) -> Result<(f64, Vec<f64>)> {
        if target_id >= self.tokenizer.vocab_size() {
            bail!("Target token id is outside the vocabulary");
        }
        let cache = self.forward(input_ids)?;
        let layout = self.layout();
        let d = self.config.d_model;
        let vocab = self.tokenizer.vocab_size();
        let seq_len = cache.input_ids.len();
        let mut gradients = vec![0.0; self.parameters.len()];
        let loss = -cache.probabilities[target_id].max(1e-12).ln();

        let mut grad_states = vec![vec![0.0; d]; seq_len];
        let mut grad_logits = cache.probabilities.clone();
        grad_logits[target_id] -= 1.0;
        let last = seq_len - 1;
        for input_dim in 0..d {
            for token_id in 0..vocab {
                let index = layout.language_head_weights.start + input_dim * vocab + token_id;
                gradients[index] += cache.final_states[last][input_dim] * grad_logits[token_id];
                grad_states[last][input_dim] += self.parameters[index] * grad_logits[token_id];
            }
        }
        for token_id in 0..vocab {
            gradients[layout.language_head_bias.start + token_id] += grad_logits[token_id];
        }

        let grad_states =
            self.backward_through_blocks(&cache, &layout, grad_states, &mut gradients);

        for (position, &token_id) in cache.input_ids.iter().enumerate() {
            for dim in 0..d {
                gradients[layout.token_embeddings.start + token_id * d + dim] +=
                    grad_states[position][dim];
                gradients[layout.position_embeddings.start + position * d + dim] +=
                    grad_states[position][dim];
            }
        }
        Ok((loss, gradients))
    }

    pub fn train_example(
        &mut self,
        input_ids: &[usize],
        target_id: usize,
        learning_rate: f64,
    ) -> Result<f64> {
        self.train_batch(&[(input_ids, target_id)], learning_rate)
    }

    /// Accumulate the mean gradient for a mini-batch and apply AdamW once.
    /// `trained_steps` counts examples for backwards-compatible reporting;
    /// the optimizer's bias-correction clock advances once per batch.
    pub fn train_batch(
        &mut self,
        examples: &[(&[usize], usize)],
        learning_rate: f64,
    ) -> Result<f64> {
        if !learning_rate.is_finite() || learning_rate <= 0.0 {
            bail!("learning_rate must be finite and > 0");
        }
        if examples.is_empty() || examples.len() > 1024 {
            bail!("Transformer mini-batch size must be between 1 and 1024");
        }
        let worker_count = Self::cpu_training_worker_count(examples.len());
        let (total_loss, mut gradients) = if worker_count == 1 {
            let mut total_loss = 0.0;
            let mut gradients = vec![0.0; self.parameters.len()];
            for (input_ids, target_id) in examples {
                let (loss, example_gradients) = self.loss_and_gradient(input_ids, *target_id)?;
                total_loss += loss;
                for (total, gradient) in gradients.iter_mut().zip(example_gradients) {
                    *total += gradient;
                }
            }
            (total_loss, gradients)
        } else {
            let model_ref: &TransformerDecoderLanguageModel = self;
            let parameter_count = self.parameters.len();
            std::thread::scope(|scope| -> Result<(f64, Vec<f64>)> {
                let chunk_size = examples.len().div_ceil(worker_count);
                let mut handles = Vec::with_capacity(worker_count);
                for chunk in examples.chunks(chunk_size) {
                    let model_ref = model_ref;
                    handles.push(scope.spawn(move || -> Result<(f64, Vec<f64>)> {
                        let mut local_loss = 0.0;
                        let mut local_gradients = vec![0.0; parameter_count];
                        for (input_ids, target_id) in chunk {
                            let (loss, example_gradients) =
                                model_ref.loss_and_gradient(input_ids, *target_id)?;
                            local_loss += loss;
                            for (total, gradient) in
                                local_gradients.iter_mut().zip(example_gradients)
                            {
                                *total += gradient;
                            }
                        }
                        Ok((local_loss, local_gradients))
                    }));
                }

                let mut total_loss = 0.0;
                let mut gradients = vec![0.0; parameter_count];
                for handle in handles {
                    let (worker_loss, worker_gradients) = handle.join().map_err(|_| {
                        anyhow::anyhow!("Transformer CPU gradient worker panicked")
                    })??;
                    total_loss += worker_loss;
                    for (total, gradient) in gradients.iter_mut().zip(worker_gradients) {
                        *total += gradient;
                    }
                }
                Ok((total_loss, gradients))
            })?
        };
        let inverse_batch_size = 1.0 / examples.len() as f64;
        gradients
            .iter_mut()
            .for_each(|gradient| *gradient *= inverse_batch_size);
        let norm = gradients
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        if !norm.is_finite() {
            bail!("Transformer gradient norm is not finite");
        }
        if norm > GRADIENT_CLIP_NORM {
            let factor = GRADIENT_CLIP_NORM / norm;
            gradients.iter_mut().for_each(|value| *value *= factor);
        }
        self.apply_adamw(&gradients, learning_rate);
        self.trained_steps += examples.len();
        Ok(total_loss * inverse_batch_size)
    }

    fn head_probabilities(
        &self,
        layout: &ParameterLayout,
        state: &[f64],
    ) -> Result<Vec<f64>> {
        let logits = linear_forward(
            &self.parameters,
            layout.language_head_weights,
            layout.language_head_bias,
            state,
            self.config.d_model,
            self.tokenizer.vocab_size(),
        );
        softmax(&logits)
    }

    /// Sum of next-token cross-entropy over supervised target positions
    /// `first_target_index..input_ids.len()` (target at index `i` is predicted
    /// from position `i - 1`), plus the supervised target count. No updates.
    pub fn supervised_sequence_loss(
        &self,
        input_ids: &[usize],
        first_target_index: usize,
    ) -> Result<(f64, usize)> {
        let cache = self.forward(input_ids)?;
        let layout = self.layout();
        let first = first_target_index.max(1);
        let mut total = 0.0;
        let mut count = 0usize;
        for target_index in first..input_ids.len() {
            let probabilities =
                self.head_probabilities(&layout, &cache.final_states[target_index - 1])?;
            total -= probabilities[input_ids[target_index]].max(1e-12).ln();
            count += 1;
        }
        Ok((total, count))
    }

    /// Mean supervised loss over a full sequence and its gradient, computed
    /// with one forward/backward pass for every supervised position instead
    /// of one pass per target token.
    fn sequence_loss_and_gradient(
        &self,
        input_ids: &[usize],
        first_target_index: usize,
    ) -> Result<(f64, usize, Vec<f64>)> {
        let cache = self.forward(input_ids)?;
        let layout = self.layout();
        let d = self.config.d_model;
        let vocab = self.tokenizer.vocab_size();
        let seq_len = input_ids.len();
        let first = first_target_index.max(1);
        let count = seq_len.saturating_sub(first);
        let mut gradients = vec![0.0; self.parameters.len()];
        if count == 0 {
            return Ok((0.0, 0, gradients));
        }
        let scale = 1.0 / count as f64;
        let mut grad_states = vec![vec![0.0; d]; seq_len];
        let mut total_loss = 0.0;
        for target_index in first..seq_len {
            let position = target_index - 1;
            let target_id = input_ids[target_index];
            let probabilities =
                self.head_probabilities(&layout, &cache.final_states[position])?;
            total_loss -= probabilities[target_id].max(1e-12).ln();
            let mut grad_logits = probabilities;
            grad_logits[target_id] -= 1.0;
            for input_dim in 0..d {
                for token_id in 0..vocab {
                    let index =
                        layout.language_head_weights.start + input_dim * vocab + token_id;
                    gradients[index] +=
                        cache.final_states[position][input_dim] * grad_logits[token_id] * scale;
                    grad_states[position][input_dim] +=
                        self.parameters[index] * grad_logits[token_id] * scale;
                }
            }
            for token_id in 0..vocab {
                gradients[layout.language_head_bias.start + token_id] +=
                    grad_logits[token_id] * scale;
            }
        }
        let grad_states =
            self.backward_through_blocks(&cache, &layout, grad_states, &mut gradients);
        for (position, &token_id) in input_ids.iter().enumerate() {
            for dim in 0..d {
                gradients[layout.token_embeddings.start + token_id * d + dim] +=
                    grad_states[position][dim];
                gradients[layout.position_embeddings.start + position * d + dim] +=
                    grad_states[position][dim];
            }
        }
        Ok((total_loss * scale, count, gradients))
    }

    /// Accumulate gradients over full sequences (each
    /// `(input_ids, first_target_index)` supervised from that target index
    /// onward) and apply AdamW once. `trained_steps` advances by the number
    /// of supervised target tokens, matching the per-token trainer's counts.
    pub fn train_sequences_batch(
        &mut self,
        sequences: &[(Vec<usize>, usize)],
        learning_rate: f64,
    ) -> Result<(f64, usize)> {
        if !learning_rate.is_finite() || learning_rate <= 0.0 {
            bail!("learning_rate must be finite and > 0");
        }
        if sequences.is_empty() || sequences.len() > 1024 {
            bail!("Transformer sequence batch size must be between 1 and 1024");
        }
        for (input_ids, first_target_index) in sequences {
            if input_ids.is_empty() || input_ids.len() > self.config.max_seq_len {
                bail!("Sequence length must be between 1 and max_seq_len");
            }
            if *first_target_index > input_ids.len() {
                bail!("first_target_index must not exceed the sequence length");
            }
        }
        let worker_count = Self::cpu_training_worker_count(sequences.len());
        let (mut total_loss, total_count, mut gradients) =
            if worker_count == 1 {
                let mut loss = 0.0;
                let mut count = 0usize;
                let mut grad = vec![0.0; self.parameters.len()];
                for (input_ids, first_target_index) in sequences {
                    let (mean_loss, n, seq_grad) =
                        self.sequence_loss_and_gradient(input_ids, *first_target_index)?;
                    loss += mean_loss * n as f64;
                    count += n;
                    for (total, g) in grad.iter_mut().zip(seq_grad) {
                        *total += g * n as f64;
                    }
                }
                (loss, count, grad)
            } else {
                let model_ref: &TransformerDecoderLanguageModel = self;
                let parameter_count = self.parameters.len();
                std::thread::scope(|scope| -> Result<(f64, usize, Vec<f64>)> {
                    let chunk_size = sequences.len().div_ceil(worker_count);
                    let mut handles = Vec::with_capacity(worker_count);
                    for chunk in sequences.chunks(chunk_size) {
                        let model_ref = model_ref;
                        handles.push(scope.spawn(move || -> Result<(f64, usize, Vec<f64>)> {
                            let mut loss = 0.0;
                            let mut count = 0usize;
                            let mut grad = vec![0.0; parameter_count];
                            for (input_ids, first_target_index) in chunk {
                                let (mean_loss, n, seq_grad) =
                                    model_ref.sequence_loss_and_gradient(
                                        input_ids,
                                        *first_target_index,
                                    )?;
                                loss += mean_loss * n as f64;
                                count += n;
                                for (total, g) in grad.iter_mut().zip(seq_grad) {
                                    *total += g * n as f64;
                                }
                            }
                            Ok((loss, count, grad))
                        }));
                    }
                    let mut loss = 0.0;
                    let mut count = 0usize;
                    let mut grad = vec![0.0; parameter_count];
                    for handle in handles {
                        let (worker_loss, worker_count, worker_grad) =
                            handle.join().map_err(|_| {
                                anyhow::anyhow!("Transformer CPU gradient worker panicked")
                            })??;
                        loss += worker_loss;
                        count += worker_count;
                        for (total, g) in grad.iter_mut().zip(worker_grad) {
                            *total += g;
                        }
                    }
                    Ok((loss, count, grad))
                })?
            };
        if total_count == 0 {
            bail!("Sequence batch contains no supervised target tokens");
        }
        let inverse = 1.0 / total_count as f64;
        gradients.iter_mut().for_each(|g| *g *= inverse);
        total_loss *= inverse;
        let norm = gradients.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !norm.is_finite() {
            bail!("Transformer gradient norm is not finite");
        }
        if norm > GRADIENT_CLIP_NORM {
            let factor = GRADIENT_CLIP_NORM / norm;
            gradients.iter_mut().for_each(|v| *v *= factor);
        }
        self.apply_adamw(&gradients, learning_rate);
        self.trained_steps += total_count;
        Ok((total_loss, total_count))
    }

    fn apply_adamw(&mut self, gradients: &[f64], learning_rate: f64) {
        self.optimizer_step += 1;
        let step = self.optimizer_step as f64;
        let bias_correction1 = 1.0 - ADAM_BETA1.powf(step);
        let bias_correction2 = 1.0 - ADAM_BETA2.powf(step);
        let layout = self.layout();
        let mut decay_mask = vec![false; self.parameters.len()];
        for span in layout.decayed_spans() {
            decay_mask[span.start..span.start + span.len].fill(true);
        }
        for index in 0..self.parameters.len() {
            let gradient = gradients[index];
            self.first_moment[index] =
                ADAM_BETA1 * self.first_moment[index] + (1.0 - ADAM_BETA1) * gradient;
            self.second_moment[index] =
                ADAM_BETA2 * self.second_moment[index] + (1.0 - ADAM_BETA2) * gradient * gradient;
            let first = self.first_moment[index] / bias_correction1;
            let second = self.second_moment[index] / bias_correction2;
            if decay_mask[index] {
                self.parameters[index] *= 1.0 - learning_rate * ADAM_WEIGHT_DECAY;
            }
            self.parameters[index] -= learning_rate * first / (second.sqrt() + ADAM_EPSILON);
        }
    }

    pub fn generate(
        &self,
        prompt: &str,
        max_new_tokens: usize,
        temperature: f64,
        seed: u64,
    ) -> Result<String> {
        if !temperature.is_finite() || temperature <= 0.0 {
            bail!("temperature must be finite and > 0");
        }
        let mut ids = self.tokenizer.encode(prompt);
        ids.pop();
        let prompt_len = ids.len();
        let mut rng = StdRng::seed_from_u64(seed);
        for _ in 0..max_new_tokens {
            let start = ids.len().saturating_sub(self.config.max_seq_len);
            let context = &ids[start..];
            let probabilities = self.next_token_probabilities(context)?;
            let next_id = sample_next_token(&probabilities, &ids, temperature, &mut rng)?;
            if next_id == self.tokenizer.eos_id() {
                break;
            }
            ids.push(next_id);
        }
        // This endpoint is a continuation generator, not a chat transcript:
        // return only newly generated token IDs, never echo the user's prompt.
        Ok(self.tokenizer.decode(&ids[prompt_len..]))
    }

    /// Generate incrementally and report newly decoded text after each sampled token.
    /// This keeps the model and sampling state alive for the whole response.
    pub fn generate_streaming<F>(
        &self,
        prompt: &str,
        max_new_tokens: usize,
        temperature: f64,
        seed: u64,
        mut on_delta: F,
    ) -> Result<String>
    where
        F: FnMut(&str),
    {
        if !temperature.is_finite() || temperature <= 0.0 {
            bail!("temperature must be finite and > 0");
        }
        let mut ids = self.tokenizer.encode(prompt);
        ids.pop();
        let mut rng = StdRng::seed_from_u64(seed);
        let mut decoded = self.tokenizer.decode(&ids);
        let mut generated = String::new();
        for _ in 0..max_new_tokens {
            let start = ids.len().saturating_sub(self.config.max_seq_len);
            let probabilities = self.next_token_probabilities(&ids[start..])?;
            let next_id = sample_next_token(&probabilities, &ids, temperature, &mut rng)?;
            if next_id == self.tokenizer.eos_id() {
                break;
            }
            ids.push(next_id);
            let current = self.tokenizer.decode(&ids);
            if let Some(delta) = current.strip_prefix(&decoded) {
                if !delta.is_empty() {
                    generated.push_str(delta);
                    on_delta(delta);
                }
            }
            decoded = current;
        }
        Ok(generated)
    }

    #[cfg(test)]
    fn parameter_layout_for_test(&self) -> ParameterLayout {
        self.layout()
    }
}

/// Apply rotary position embeddings (or their transpose when `inverse`)
/// to every row, rotating dimension pairs within each attention head by an
/// angle proportional to the absolute position. Odd trailing dimensions of
/// an odd head_dim are left unchanged.
fn apply_rope(states: &mut [Vec<f64>], head_dim: usize, inverse: bool) {
    if head_dim < 2 {
        return;
    }
    for (position, row) in states.iter_mut().enumerate() {
        let mut head_start = 0usize;
        while head_start + head_dim <= row.len() {
            let mut i = 0usize;
            while i + 1 < head_dim {
                let theta = position as f64 * 10_000f64.powf(-(i as f64) / head_dim as f64);
                let (sin, cos) = theta.sin_cos();
                let (sin, cos) = if inverse { (-sin, cos) } else { (sin, cos) };
                let idx = head_start + i;
                let x0 = row[idx];
                let x1 = row[idx + 1];
                row[idx] = x0 * cos - x1 * sin;
                row[idx + 1] = x0 * sin + x1 * cos;
                i += 2;
            }
            head_start += head_dim;
        }
    }
}

/// Restrict sampling to the model's strongest candidates and discourage
/// pathological repetition. This improves decoding stability; it cannot
/// compensate for an under-trained or provenance-ineligible checkpoint.
fn sample_next_token(
    probabilities: &[f64],
    history: &[usize],
    temperature: f64,
    rng: &mut StdRng,
) -> Result<usize> {
    const TOP_K: usize = 16;
    if probabilities.len() < 4
        || !temperature.is_finite()
        || temperature <= 0.0
        || probabilities.iter().any(|p| !p.is_finite() || *p < 0.0)
    {
        bail!("Invalid next-token probability distribution");
    }

    // NOTE: repetition handling lives in the preview endpoint's
    // post-processing guardrail, not here. Stronger in-sampler penalties
    // and n-gram hard blocks were measured to push this tiny checkpoint off
    // its memorized canonical paths within the first tokens.
    let mut candidates: Vec<(usize, f64)> = probabilities
        .iter()
        .enumerate()
        // PAD, UNK and BOS are never valid generated text.
        .filter(|(token_id, _)| *token_id > 2)
        .map(|(token_id, probability)| {
            let mut score = probability.max(1e-12).ln() / temperature;
            let repeats = history
                .iter()
                .rev()
                .take(64)
                .filter(|&&seen| seen == token_id)
                .count();
            if repeats > 1 {
                score -= 0.65 * (repeats - 1) as f64;
            }
            if history.last() == Some(&token_id) {
                score -= 0.8;
            }
            (token_id, score)
        })
        .collect();
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    candidates.truncate(TOP_K.min(candidates.len()));
    if candidates.is_empty() {
        bail!("No valid next-token candidates");
    }

    let maximum = candidates
        .iter()
        .map(|(_, score)| *score)
        .fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = candidates
        .iter()
        .map(|(_, score)| (*score - maximum).exp())
        .collect();
    let distribution = WeightedIndex::new(&weights)
        .map_err(|error| anyhow::anyhow!("cannot sample next token: {error}"))?;
    Ok(candidates[distribution.sample(rng)].0)
}

fn initialize_linear(
    parameters: &mut [f64],
    weights: Span,
    input: usize,
    output: usize,
    rng: &mut StdRng,
) {
    let scale = (2.0 / (input + output) as f64).sqrt();
    for value in &mut parameters[weights.start..weights.start + weights.len] {
        *value = sample_standard_normal(rng) * scale;
    }
}

fn linear_forward(
    parameters: &[f64],
    weights: Span,
    bias: Span,
    input: &[f64],
    input_size: usize,
    output_size: usize,
) -> Vec<f64> {
    let mut output = vec![0.0; output_size];
    for out in 0..output_size {
        output[out] = parameters[bias.start + out]
            + (0..input_size)
                .map(|inside| {
                    input[inside] * parameters[weights.start + inside * output_size + out]
                })
                .sum::<f64>();
    }
    output
}

fn softmax(logits: &[f64]) -> Result<Vec<f64>> {
    if logits.is_empty() || logits.iter().any(|value| !value.is_finite()) {
        bail!("Softmax requires finite non-empty logits");
    }
    let maximum = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut probabilities: Vec<f64> = logits.iter().map(|value| (value - maximum).exp()).collect();
    let sum = probabilities.iter().sum::<f64>();
    if !sum.is_finite() || sum <= 0.0 {
        bail!("Softmax normalization failed");
    }
    probabilities.iter_mut().for_each(|value| *value /= sum);
    Ok(probabilities)
}

fn layer_norm(input: &[f64], gamma: &[f64], beta: &[f64]) -> (Vec<f64>, Vec<f64>, f64) {
    let mean = input.iter().sum::<f64>() / input.len() as f64;
    let variance = input
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / input.len() as f64;
    let inverse_std = 1.0 / (variance + LAYER_NORM_EPSILON).sqrt();
    let xhat: Vec<f64> = input
        .iter()
        .map(|value| (value - mean) * inverse_std)
        .collect();
    let output = xhat
        .iter()
        .zip(gamma)
        .zip(beta)
        .map(|((normalized, scale), shift)| normalized * scale + shift)
        .collect();
    (output, xhat, inverse_std)
}

fn layer_norm_backward(
    grad_output: &[f64],
    xhat: &[f64],
    inverse_std: f64,
    gamma: &[f64],
    gradients: &mut [f64],
    gamma_span: Span,
    beta_span: Span,
) -> Vec<f64> {
    let size = grad_output.len();
    let grad_xhat: Vec<f64> = grad_output
        .iter()
        .zip(gamma)
        .map(|(gradient, scale)| gradient * scale)
        .collect();
    let sum_grad = grad_xhat.iter().sum::<f64>();
    let sum_grad_xhat = grad_xhat
        .iter()
        .zip(xhat)
        .map(|(gradient, normalized)| gradient * normalized)
        .sum::<f64>();
    for index in 0..size {
        gradients[gamma_span.start + index] += grad_output[index] * xhat[index];
        gradients[beta_span.start + index] += grad_output[index];
    }
    (0..size)
        .map(|index| {
            inverse_std / size as f64
                * (size as f64 * grad_xhat[index] - sum_grad - xhat[index] * sum_grad_xhat)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_model_with_layers(n_layers: usize) -> TransformerDecoderLanguageModel {
        let tokenizer =
            Tokenizer::fit(["hana hoc ai", "hana hoc rust", "mo hinh ngon ngu"], 32).unwrap();
        TransformerDecoderLanguageModel::init(
            tokenizer,
            TransformerConfig {
                d_model: 8,
                n_heads: 2,
                n_layers,
                max_seq_len: 8,
                ff_hidden_size: 16,
                seed: 13,
                use_rope: false,
            },
        )
        .unwrap()
    }

    fn tiny_model() -> TransformerDecoderLanguageModel {
        tiny_model_with_layers(1)
    }

    #[test]
    fn streaming_generation_emits_the_same_text_it_returns_without_prompt_prefix() {
        let model = tiny_model();
        let mut chunks = Vec::new();
        let generated = model
            .generate_streaming("hana", 6, 0.8, 19, |delta| chunks.push(delta.to_string()))
            .unwrap();
        assert_eq!(chunks.concat(), generated);
    }

    #[test]
    fn generation_sampler_never_emits_padding_unknown_or_bos_tokens() {
        let probabilities = [0.70, 0.20, 0.08, 0.015, 0.005];
        let mut rng = StdRng::seed_from_u64(42);
        let token_id = sample_next_token(&probabilities, &[2, 4, 4], 0.65, &mut rng).unwrap();
        assert!(
            token_id > 2,
            "special token {token_id} must not be generated"
        );
    }

    #[test]
    fn transformer_forward_returns_valid_probabilities_and_context_sensitive_outputs() {
        let model = tiny_model();
        let tokenizer = &model.tokenizer;
        let first = tokenizer.encode("hana hoc");
        let second = tokenizer.encode("mo hinh");
        let first_probs = model
            .next_token_probabilities(&first[..first.len() - 1])
            .unwrap();
        let second_probs = model
            .next_token_probabilities(&second[..second.len() - 1])
            .unwrap();
        assert!((first_probs.iter().sum::<f64>() - 1.0).abs() < 1e-10);
        assert!((second_probs.iter().sum::<f64>() - 1.0).abs() < 1e-10);
        assert!(first_probs
            .iter()
            .all(|value| value.is_finite() && *value >= 0.0));
        assert_ne!(first_probs, second_probs);
    }

    #[test]
    fn causal_attention_does_not_let_future_tokens_change_earlier_hidden_states() {
        let model = tiny_model_with_layers(2);
        let first = model.tokenizer.encode("hana hoc");
        let longer = model.tokenizer.encode("hana hoc ai");
        let first_cache = model.forward(&first[..first.len() - 1]).unwrap();
        let longer_cache = model.forward(&longer[..longer.len() - 1]).unwrap();
        for (short_layer, long_layer) in first_cache
            .block_caches
            .iter()
            .zip(&longer_cache.block_caches)
        {
            for dim in 0..model.config.d_model {
                assert!((short_layer.norm1[0][dim] - long_layer.norm1[0][dim]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn transformer_manual_gradient_matches_finite_difference_across_the_decoder() {
        let model = tiny_model();
        let ids = model.tokenizer.encode("hana hoc");
        let input = &ids[..ids.len() - 1];
        let target = ids[ids.len() - 1];
        let (_, gradients) = model.loss_and_gradient(input, target).unwrap();
        let layout = model.parameter_layout_for_test();
        let block = &layout.blocks[0];
        let indices = [
            layout.token_embeddings.start + ids[0] * model.config.d_model,
            layout.position_embeddings.start + model.config.d_model,
            block.query_weights.start + 2,
            block.key_weights.start + 4,
            block.value_weights.start + 5,
            block.attention_output_weights.start + 3,
            block.norm1_gamma.start + 2,
            block.ff1_weights.start + 2,
            block.ff2_weights.start + 3,
            block.norm2_gamma.start + 1,
            layout.language_head_weights.start + target,
            layout.language_head_bias.start + target,
        ];
        let epsilon = 1e-5;
        for index in indices {
            let mut plus = model.clone();
            plus.parameters[index] += epsilon;
            let mut minus = model.clone();
            minus.parameters[index] -= epsilon;
            let numerical = (plus.loss(input, target).unwrap()
                - minus.loss(input, target).unwrap())
                / (2.0 * epsilon);
            let analytic = gradients[index];
            assert!(
                (numerical - analytic).abs() < 1e-5,
                "finite difference mismatch at parameter {index}: numeric={numerical}, analytic={analytic}"
            );
        }
    }

    #[test]
    fn sequence_gradient_matches_finite_difference_across_supervised_positions() {
        let model = tiny_model_with_layers(2);
        let ids = model.tokenizer.encode("hana hoc ai");
        let first_target = 2;
        let (mean_loss, count, gradients) =
            model.sequence_loss_and_gradient(&ids, first_target).unwrap();
        assert_eq!(count, ids.len() - first_target);
        assert!(count >= 2, "test needs multiple supervised positions");
        let (sum, count2) = model.supervised_sequence_loss(&ids, first_target).unwrap();
        assert_eq!(count2, count);
        assert!((sum / count as f64 - mean_loss).abs() < 1e-12);
        let mean_of = |m: &TransformerDecoderLanguageModel| {
            let (s, c) = m.supervised_sequence_loss(&ids, first_target).unwrap();
            s / c as f64
        };
        let layout = model.parameter_layout_for_test();
        let vocab = model.tokenizer.vocab_size();
        let first_block = &layout.blocks[0];
        let last_block = &layout.blocks[layout.blocks.len() - 1];
        let indices = [
            layout.token_embeddings.start + ids[0] * model.config.d_model,
            layout.position_embeddings.start + model.config.d_model,
            first_block.query_weights.start + 3,
            first_block.ff1_weights.start + 5,
            last_block.ff2_weights.start + 2,
            last_block.norm2_gamma.start + 1,
            layout.language_head_weights.start + ids[first_target],
            layout.language_head_weights.start
                + model.config.d_model * vocab
                + ids[ids.len() - 1],
            layout.language_head_bias.start + ids[first_target],
        ];
        let epsilon = 1e-5;
        for index in indices {
            let mut plus = model.clone();
            plus.parameters[index] += epsilon;
            let mut minus = model.clone();
            minus.parameters[index] -= epsilon;
            let numerical = (mean_of(&plus) - mean_of(&minus)) / (2.0 * epsilon);
            assert!(
                (numerical - gradients[index]).abs() < 1e-5,
                "sequence finite difference mismatch at {index}: numeric={numerical}, analytic={}",
                gradients[index]
            );
        }
    }

    #[test]
    fn rope_sequence_gradient_matches_finite_difference() {
        let mut model = tiny_model_with_layers(2);
        model.config.use_rope = true;
        let ids = model.tokenizer.encode("hana hoc ai");
        let first_target = 2;
        let (_, count, gradients) =
            model.sequence_loss_and_gradient(&ids, first_target).unwrap();
        assert_eq!(count, ids.len() - first_target);
        let mean_of = |m: &TransformerDecoderLanguageModel| {
            let (s, c) = m.supervised_sequence_loss(&ids, first_target).unwrap();
            s / c as f64
        };
        let layout = model.parameter_layout_for_test();
        let block = &layout.blocks[0];
        let indices = [
            layout.token_embeddings.start + ids[0] * model.config.d_model,
            block.query_weights.start + 2,
            block.key_weights.start + 5,
            block.attention_output_weights.start + 1,
            block.ff1_weights.start + 3,
            layout.language_head_weights.start + ids[first_target],
        ];
        let epsilon = 1e-5;
        for index in indices {
            let mut plus = model.clone();
            plus.parameters[index] += epsilon;
            let mut minus = model.clone();
            minus.parameters[index] -= epsilon;
            let numerical = (mean_of(&plus) - mean_of(&minus)) / (2.0 * epsilon);
            assert!(
                (numerical - gradients[index]).abs() < 1e-5,
                "rope finite difference mismatch at {index}: numeric={numerical}, analytic={}",
                gradients[index]
            );
        }
        // RoPE must actually change outputs vs the same weights without it.
        let mut plain = model.clone();
        plain.config.use_rope = false;
        assert_ne!(
            model.next_token_probabilities(&ids[..ids.len() - 1]).unwrap(),
            plain.next_token_probabilities(&ids[..ids.len() - 1]).unwrap()
        );
    }

    #[test]
    fn sequence_batch_training_reduces_supervised_loss() {
        let mut model = tiny_model();
        let ids = model.tokenizer.encode("hana hoc ai");
        let before = {
            let (sum, count) = model.supervised_sequence_loss(&ids, 1).unwrap();
            sum / count as f64
        };
        for _ in 0..40 {
            model
                .train_sequences_batch(&[(ids.clone(), 1)], 0.01)
                .unwrap();
        }
        let after = {
            let (sum, count) = model.supervised_sequence_loss(&ids, 1).unwrap();
            sum / count as f64
        };
        assert!(after < before, "sequence loss should decrease: {before} -> {after}");
        assert_eq!(model.optimizer_step_count(), 40);
    }

    #[test]
    fn stacked_decoder_backprop_matches_finite_difference_in_first_and_last_blocks() {
        let model = tiny_model_with_layers(2);
        let ids = model.tokenizer.encode("hana hoc ai");
        let input = &ids[..ids.len() - 1];
        let target = ids[ids.len() - 1];
        let (_, gradients) = model.loss_and_gradient(input, target).unwrap();
        let layout = model.parameter_layout_for_test();
        assert_eq!(layout.blocks.len(), 2);
        let first = &layout.blocks[0];
        let last = &layout.blocks[1];
        let indices = [
            first.query_weights.start + 3,
            first.key_weights.start + 5,
            first.ff1_weights.start + 7,
            first.norm2_gamma.start + 2,
            last.query_weights.start + 4,
            last.value_weights.start + 6,
            last.attention_output_weights.start + 2,
            last.ff2_weights.start + 9,
            last.norm1_gamma.start + 1,
            layout.token_embeddings.start + ids[0] * model.config.d_model + 1,
        ];
        let epsilon = 1e-5;
        for index in indices {
            let mut plus = model.clone();
            plus.parameters[index] += epsilon;
            let mut minus = model.clone();
            minus.parameters[index] -= epsilon;
            let numerical = (plus.loss(input, target).unwrap()
                - minus.loss(input, target).unwrap())
                / (2.0 * epsilon);
            let analytic = gradients[index];
            assert!(
                (numerical - analytic).abs() < 2e-5,
                "stacked finite difference mismatch at parameter {index}: numeric={numerical}, analytic={analytic}"
            );
        }
    }

    #[test]
    fn stacked_decoder_trains_and_reduces_tiny_corpus_loss() {
        let mut model = tiny_model_with_layers(2);
        let encoded = model.tokenizer.encode("hana hoc ai");
        let examples: Vec<(Vec<usize>, usize)> = (1..encoded.len())
            .map(|target_index| (encoded[..target_index].to_vec(), encoded[target_index]))
            .collect();
        let before = examples
            .iter()
            .map(|(input, target)| model.loss(input, *target).unwrap())
            .sum::<f64>()
            / examples.len() as f64;
        for _ in 0..100 {
            for (input, target) in &examples {
                model.train_example(input, *target, 0.008).unwrap();
            }
        }
        let after = examples
            .iter()
            .map(|(input, target)| model.loss(input, *target).unwrap())
            .sum::<f64>()
            / examples.len() as f64;
        assert!(
            after < before,
            "two-block Transformer loss did not decrease: {before} -> {after}"
        );
    }

    #[test]
    fn transformer_trains_with_adamw_and_reduces_tiny_corpus_loss() {
        let mut model = tiny_model();
        let encoded = model.tokenizer.encode("hana hoc ai");
        let examples: Vec<(Vec<usize>, usize)> = (1..encoded.len())
            .map(|target_index| (encoded[..target_index].to_vec(), encoded[target_index]))
            .collect();
        let before = examples
            .iter()
            .map(|(input, target)| model.loss(input, *target).unwrap())
            .sum::<f64>()
            / examples.len() as f64;
        for _ in 0..120 {
            for (input, target) in &examples {
                model.train_example(input, *target, 0.01).unwrap();
            }
        }
        let after = examples
            .iter()
            .map(|(input, target)| model.loss(input, *target).unwrap())
            .sum::<f64>()
            / examples.len() as f64;
        assert!(
            after < before,
            "Transformer loss did not decrease: {before} -> {after}"
        );
        assert_eq!(model.trained_steps, examples.len() * 120);
        assert!(model.first_moment.iter().any(|value| value.abs() > 0.0));
    }

    #[test]
    fn mini_batch_averages_gradients_and_advances_adam_once_per_batch() {
        let mut single = tiny_model();
        let mut batched = single.clone();
        let ids = single.tokenizer.encode("hana hoc ai");
        let input = &ids[..ids.len() - 1];
        let target = ids[ids.len() - 1];

        single.train_example(input, target, 0.004).unwrap();
        batched
            .train_batch(&[(input, target), (input, target)], 0.004)
            .unwrap();

        assert_eq!(single.parameters, batched.parameters);
        assert_eq!(single.first_moment, batched.first_moment);
        assert_eq!(single.second_moment, batched.second_moment);
        assert_eq!(single.optimizer_step, 1);
        assert_eq!(batched.optimizer_step, 1);
        assert_eq!(single.trained_steps, 1);
        assert_eq!(batched.trained_steps, 2);
    }

    #[test]
    fn mini_batch_rejects_empty_batches() {
        let mut model = tiny_model();
        let error = model.train_batch(&[], 0.001).unwrap_err();
        assert!(error.to_string().contains("mini-batch size"));
    }

    #[test]
    fn memory_estimator_matches_parameter_layout_and_scales_with_batch_workers() {
        let config = TransformerConfig {
            d_model: 32,
            n_heads: 4,
            n_layers: 1,
            max_seq_len: 32,
            ff_hidden_size: 64,
            seed: 42,
            use_rope: false,
        };
        let single =
            TransformerDecoderLanguageModel::estimate_training_memory(&config, 256, 1).unwrap();
        let batched =
            TransformerDecoderLanguageModel::estimate_training_memory(&config, 256, 4).unwrap();
        assert_eq!(single.parameter_count, 26_208);
        assert_eq!(batched.parameter_count, 26_208);
        assert_eq!(single.cpu_parallel_workers, 1);
        assert_eq!(batched.cpu_parallel_workers, 4);
        assert!(batched.gradient_buffer_bytes > single.gradient_buffer_bytes);
        assert!(batched.estimated_peak_training_bytes > batched.persistent_model_bytes);
    }

    #[test]
    fn checkpoint_validation_rejects_parameter_shape_mismatch_without_panicking() {
        let mut model = tiny_model();
        model.parameters.pop();
        let error = model.validate_checkpoint_state().unwrap_err();
        assert!(error.to_string().contains("parameter count mismatch"));
    }

    #[test]
    fn checkpoint_validation_rejects_non_finite_parameters_and_optimizer_state() {
        let mut bad_parameter = tiny_model();
        bad_parameter.parameters[0] = f64::NAN;
        assert!(bad_parameter
            .validate_checkpoint_state()
            .unwrap_err()
            .to_string()
            .contains("non-finite parameters"));

        let mut bad_optimizer = tiny_model();
        bad_optimizer.validate_optimizer_state().unwrap();
        bad_optimizer.first_moment[0] = f64::INFINITY;
        assert!(bad_optimizer
            .validate_checkpoint_state()
            .unwrap_err()
            .to_string()
            .contains("non-finite optimizer state"));
    }

    #[test]
    fn checkpoint_validation_rejects_invalid_architecture_dimensions() {
        let mut model = tiny_model();
        model.config.n_heads = 3;
        assert!(model
            .validate_checkpoint_state()
            .unwrap_err()
            .to_string()
            .contains("invalid model configuration"));
    }
}

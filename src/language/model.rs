use anyhow::{bail, Result};
use ndarray::{Array1, Array2};
use rand::distributions::{Distribution, WeightedIndex};
use rand::rngs::StdRng;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};

use crate::language::tokenizer::Tokenizer;
use crate::utils::sample_standard_normal;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeuralBigramLanguageModel {
    /// Token embedding table, shape `(vocabulary, hidden_size)`.
    pub embeddings: Array2<f64>,
    /// Projection from the previous-token embedding to next-token logits.
    pub output_weights: Array2<f64>,
    pub output_bias: Array1<f64>,
    pub tokenizer: Tokenizer,
    pub hidden_size: usize,
    pub trained_steps: usize,
}

impl NeuralBigramLanguageModel {
    pub fn init(tokenizer: Tokenizer, hidden_size: usize, seed: u64) -> Result<Self> {
        if tokenizer.vocab_size() < 4 || hidden_size == 0 {
            bail!("Language model needs a vocabulary >= 4 and hidden_size >= 1");
        }
        let vocab = tokenizer.vocab_size();
        let mut rng = StdRng::seed_from_u64(seed);
        let embeddings = Array2::from_shape_fn((vocab, hidden_size), |_| {
            sample_standard_normal(&mut rng) * (1.0 / hidden_size as f64).sqrt()
        });
        let output_weights = Array2::from_shape_fn((hidden_size, vocab), |_| {
            sample_standard_normal(&mut rng) * (1.0 / hidden_size as f64).sqrt()
        });
        Ok(Self {
            embeddings,
            output_weights,
            output_bias: Array1::zeros(vocab),
            tokenizer,
            hidden_size,
            trained_steps: 0,
        })
    }

    fn probabilities(&self, input_id: usize) -> Result<Vec<f64>> {
        if input_id >= self.tokenizer.vocab_size() {
            bail!("input token id is outside the vocabulary");
        }
        let hidden = self.embeddings.row(input_id);
        let mut logits = vec![0.0; self.tokenizer.vocab_size()];
        let mut max_logit = f64::NEG_INFINITY;
        for (token_id, logit) in logits.iter_mut().enumerate() {
            *logit = self.output_bias[token_id]
                + (0..self.hidden_size)
                    .map(|d| hidden[d] * self.output_weights[[d, token_id]])
                    .sum::<f64>();
            max_logit = max_logit.max(*logit);
        }
        let mut sum = 0.0;
        for value in &mut logits {
            *value = (*value - max_logit).exp();
            sum += *value;
        }
        if !sum.is_finite() || sum <= 0.0 {
            bail!("softmax normalization failed");
        }
        for value in &mut logits {
            *value /= sum;
        }
        Ok(logits)
    }

    pub fn train_pair(
        &mut self,
        input_id: usize,
        target_id: usize,
        learning_rate: f64,
    ) -> Result<f64> {
        if input_id >= self.tokenizer.vocab_size() || target_id >= self.tokenizer.vocab_size() {
            bail!("training token id is outside the vocabulary");
        }
        if !learning_rate.is_finite() || learning_rate <= 0.0 {
            bail!("learning_rate must be finite and > 0");
        }
        let probabilities = self.probabilities(input_id)?;
        let loss = -probabilities[target_id].max(1e-12).ln();
        let mut grad_logits = probabilities;
        grad_logits[target_id] -= 1.0;

        let hidden: Vec<f64> = self.embeddings.row(input_id).iter().copied().collect();
        let mut grad_hidden = vec![0.0; self.hidden_size];
        for d in 0..self.hidden_size {
            for token_id in 0..self.tokenizer.vocab_size() {
                grad_hidden[d] += self.output_weights[[d, token_id]] * grad_logits[token_id];
            }
        }
        for d in 0..self.hidden_size {
            for token_id in 0..self.tokenizer.vocab_size() {
                self.output_weights[[d, token_id]] -=
                    learning_rate * hidden[d] * grad_logits[token_id];
            }
            self.embeddings[[input_id, d]] -= learning_rate * grad_hidden[d];
        }
        for (bias, gradient) in self.output_bias.iter_mut().zip(grad_logits) {
            *bias -= learning_rate * gradient;
        }
        self.trained_steps += 1;
        Ok(loss)
    }

    pub fn next_token_probabilities(&self, input_id: usize) -> Result<Vec<f64>> {
        self.probabilities(input_id)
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
        ids.pop(); // Remove EOS so generation continues after the prompt.
        let mut rng = StdRng::seed_from_u64(seed);
        for _ in 0..max_new_tokens {
            let input_id = *ids.last().unwrap_or(&self.tokenizer.bos_id());
            let mut probabilities = self.probabilities(input_id)?;
            for probability in &mut probabilities {
                *probability = probability.max(1e-12).ln() / temperature;
            }
            let max_logit = probabilities
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            for probability in &mut probabilities {
                *probability = (*probability - max_logit).exp();
            }
            // Never generate padding or the BOS marker.
            probabilities[0] = 0.0;
            probabilities[self.tokenizer.bos_id()] = 0.0;
            let distribution = WeightedIndex::new(&probabilities)
                .map_err(|error| anyhow::anyhow!("cannot sample next token: {error}"))?;
            let next_id = distribution.sample(&mut rng);
            if next_id == self.tokenizer.eos_id() {
                break;
            }
            ids.push(next_id);
        }
        Ok(self.tokenizer.decode(&ids))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_initializes_learns_and_generates_only_known_tokens() {
        let tokenizer = Tokenizer::fit(["hana hoc ai", "hana hoc rust"], 32).unwrap();
        let mut model = NeuralBigramLanguageModel::init(tokenizer, 12, 7).unwrap();
        let ids = model.tokenizer.encode("hana hoc ai");
        let before = model.next_token_probabilities(ids[1]).unwrap()[ids[2]];
        for _ in 0..100 {
            for pair in ids.windows(2) {
                model.train_pair(pair[0], pair[1], 0.1).unwrap();
            }
        }
        let after = model.next_token_probabilities(ids[1]).unwrap()[ids[2]];
        assert!(
            after > before,
            "expected learned next-token probability to rise: {before} -> {after}"
        );
        assert_eq!(model.trained_steps, 400);
        let generated = model.generate("hana", 4, 0.8, 42).unwrap();
        assert!(generated.starts_with("hana"));
    }
}

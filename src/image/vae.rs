//! From-scratch class-conditional VAE for tiny grayscale images.
//!
//! Encoder: `[pixels, class one-hot] -> dense ReLU -> (mu, logvar)`.
//! Decoder: `[latent, class one-hot] -> dense ReLU -> Bernoulli pixel logits`.
//! Trained in pure Rust with mini-batch Adam on the ELBO objective:
//! `mean_pixel_BCE + beta * mean_latent_KL`.
//!
//! This is a deliberately small educational generative model, not a diffusion
//! model or a production photo generator. Samples are low-resolution and can
//! only reflect the distribution of the training folder.

use std::path::Path;

use anyhow::{bail, Context, Result};
use ndarray::Array2;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};

use crate::utils::io::{read_json, write_json};
use crate::utils::{round6, sample_standard_normal};

use super::dataset::ImageDataset;
use super::optim::{AdamConfig, AdamSlot};

const LOGVAR_MIN: f64 = -8.0;
const LOGVAR_MAX: f64 = 8.0;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Vae {
    pub image_size: usize,
    pub classes: Vec<String>,
    pub hidden_size: usize,
    pub latent_dim: usize,
    /// Encoder first layer `[hidden][pixels + classes]`.
    pub w_eh: Vec<f64>,
    pub b_eh: Vec<f64>,
    /// Encoder mean head `[latent][hidden]`.
    pub w_em: Vec<f64>,
    pub b_em: Vec<f64>,
    /// Encoder log-variance head `[latent][hidden]`.
    pub w_ev: Vec<f64>,
    pub b_ev: Vec<f64>,
    /// Decoder first layer `[hidden][latent + classes]`.
    pub w_dh: Vec<f64>,
    pub b_dh: Vec<f64>,
    /// Decoder output layer `[pixels][hidden]`.
    pub w_do: Vec<f64>,
    pub b_do: Vec<f64>,
}

fn sigmoid(value: f64) -> f64 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exp = value.exp();
        exp / (1.0 + exp)
    }
}

fn softplus(value: f64) -> f64 {
    if value > 0.0 {
        value + (-value).exp().ln_1p()
    } else {
        value.exp().ln_1p()
    }
}

fn relu(value: f64) -> f64 {
    if value > 0.0 {
        value
    } else {
        0.0
    }
}

struct Encoded {
    input: Vec<f64>,
    pre: Vec<f64>,
    hidden: Vec<f64>,
    mu: Vec<f64>,
    logvar: Vec<f64>,
    logvar_in_range: Vec<bool>,
}

struct Decoded {
    input: Vec<f64>,
    pre: Vec<f64>,
    hidden: Vec<f64>,
    logits: Vec<f64>,
    probs: Vec<f64>,
}

fn one_hot(classes: usize, class_index: usize) -> Vec<f64> {
    let mut values = vec![0.0; classes];
    values[class_index] = 1.0;
    values
}

impl Vae {
    pub fn new(
        image_size: usize,
        classes: Vec<String>,
        hidden_size: usize,
        latent_dim: usize,
        seed: u64,
    ) -> Result<Self> {
        if !(8..=64).contains(&image_size) {
            bail!("image_size must be between 8 and 64 pixels");
        }
        if classes.is_empty() || classes.len() > 256 {
            bail!("VAE needs between 1 and 256 classes");
        }
        if classes.iter().any(|name| name.trim().is_empty()) {
            bail!("image class names must not be empty");
        }
        if hidden_size == 0 || hidden_size > 256 {
            bail!("hidden_size must be between 1 and 256");
        }
        if latent_dim == 0 || latent_dim > 64 {
            bail!("latent_dim must be between 1 and 64");
        }
        let pixels = image_size * image_size;
        let n_classes = classes.len();
        let enc_in = pixels + n_classes;
        let dec_in = latent_dim + n_classes;
        let mut rng = StdRng::seed_from_u64(seed);

        let mut fill_normal = |len: usize, scale: f64| -> Vec<f64> {
            let mut values = vec![0.0; len];
            for value in &mut values {
                *value = sample_standard_normal(&mut rng) * scale;
            }
            values
        };
        let w_eh = fill_normal(hidden_size * enc_in, (2.0 / enc_in as f64).sqrt());
        let b_eh = vec![0.0; hidden_size];
        let w_em = fill_normal(latent_dim * hidden_size, (1.0 / hidden_size as f64).sqrt());
        let b_em = vec![0.0; latent_dim];
        let w_ev = fill_normal(
            latent_dim * hidden_size,
            (1.0 / hidden_size as f64).sqrt() * 0.1,
        );
        let b_ev = vec![0.0; latent_dim];
        let w_dh = fill_normal(hidden_size * dec_in, (2.0 / dec_in as f64).sqrt());
        let b_dh = vec![0.0; hidden_size];
        let w_do = fill_normal(pixels * hidden_size, (1.0 / hidden_size as f64).sqrt());
        let b_do = vec![0.0; pixels];

        Ok(Self {
            image_size,
            classes,
            hidden_size,
            latent_dim,
            w_eh,
            b_eh,
            w_em,
            b_em,
            w_ev,
            b_ev,
            w_dh,
            b_dh,
            w_do,
            b_do,
        })
    }

    pub fn n_pixels(&self) -> usize {
        self.image_size * self.image_size
    }

    pub fn n_classes(&self) -> usize {
        self.classes.len()
    }

    fn enc_input_dim(&self) -> usize {
        self.n_pixels() + self.n_classes()
    }

    fn dec_input_dim(&self) -> usize {
        self.latent_dim + self.n_classes()
    }

    pub fn validate(&self) -> Result<()> {
        if !(8..=64).contains(&self.image_size) {
            bail!("VAE image_size is out of range");
        }
        if self.classes.is_empty() || self.classes.len() > 256 {
            bail!("VAE class count is out of range");
        }
        if self.hidden_size == 0 || self.hidden_size > 256 {
            bail!("VAE hidden_size is out of range");
        }
        if self.latent_dim == 0 || self.latent_dim > 64 {
            bail!("VAE latent_dim is out of range");
        }
        let pixels = self.n_pixels();
        let enc_in = self.enc_input_dim();
        let dec_in = self.dec_input_dim();
        let shapes_ok = self.w_eh.len() == self.hidden_size * enc_in
            && self.b_eh.len() == self.hidden_size
            && self.w_em.len() == self.latent_dim * self.hidden_size
            && self.b_em.len() == self.latent_dim
            && self.w_ev.len() == self.latent_dim * self.hidden_size
            && self.b_ev.len() == self.latent_dim
            && self.w_dh.len() == self.hidden_size * dec_in
            && self.b_dh.len() == self.hidden_size
            && self.w_do.len() == pixels * self.hidden_size
            && self.b_do.len() == pixels;
        if !shapes_ok {
            bail!("VAE weight shapes do not match its architecture");
        }
        if self
            .w_eh
            .iter()
            .chain(self.b_eh.iter())
            .chain(self.w_em.iter())
            .chain(self.b_em.iter())
            .chain(self.w_ev.iter())
            .chain(self.b_ev.iter())
            .chain(self.w_dh.iter())
            .chain(self.b_dh.iter())
            .chain(self.w_do.iter())
            .chain(self.b_do.iter())
            .any(|value| !value.is_finite())
        {
            bail!("VAE contains non-finite weights");
        }
        Ok(())
    }

    fn encode(&self, x: &[f64], class_index: usize) -> Encoded {
        let classes = self.n_classes();
        let enc_in = self.enc_input_dim();
        let hidden = self.hidden_size;
        let latent = self.latent_dim;

        let mut input = Vec::with_capacity(enc_in);
        input.extend_from_slice(x);
        input.extend(one_hot(classes, class_index));

        let mut pre = vec![0.0; hidden];
        let mut h = vec![0.0; hidden];
        for unit in 0..hidden {
            let row = &self.w_eh[unit * enc_in..(unit + 1) * enc_in];
            let mut sum = self.b_eh[unit];
            for j in 0..enc_in {
                sum += row[j] * input[j];
            }
            pre[unit] = sum;
            h[unit] = relu(sum);
        }
        let mut mu = vec![0.0; latent];
        let mut logvar = vec![0.0; latent];
        let mut logvar_in_range = vec![true; latent];
        for l in 0..latent {
            let row_mu = &self.w_em[l * hidden..(l + 1) * hidden];
            let row_ev = &self.w_ev[l * hidden..(l + 1) * hidden];
            let mut sum_mu = self.b_em[l];
            let mut raw_lv = self.b_ev[l];
            for unit in 0..hidden {
                sum_mu += row_mu[unit] * h[unit];
                raw_lv += row_ev[unit] * h[unit];
            }
            mu[l] = sum_mu;
            logvar_in_range[l] = raw_lv > LOGVAR_MIN && raw_lv < LOGVAR_MAX;
            logvar[l] = raw_lv.clamp(LOGVAR_MIN, LOGVAR_MAX);
        }
        Encoded {
            input,
            pre,
            hidden: h,
            mu,
            logvar,
            logvar_in_range,
        }
    }

    fn decode_from_latent(&self, z: &[f64], class_index: usize) -> Decoded {
        let pixels = self.n_pixels();
        let classes = self.n_classes();
        let dec_in = self.dec_input_dim();
        let hidden = self.hidden_size;

        let mut input = Vec::with_capacity(dec_in);
        input.extend_from_slice(z);
        input.extend(one_hot(classes, class_index));

        let mut pre = vec![0.0; hidden];
        let mut h = vec![0.0; hidden];
        for unit in 0..hidden {
            let row = &self.w_dh[unit * dec_in..(unit + 1) * dec_in];
            let mut sum = self.b_dh[unit];
            for j in 0..dec_in {
                sum += row[j] * input[j];
            }
            pre[unit] = sum;
            h[unit] = relu(sum);
        }
        let mut logits = vec![0.0; pixels];
        let mut probs = vec![0.0; pixels];
        for p in 0..pixels {
            let row = &self.w_do[p * hidden..(p + 1) * hidden];
            let mut sum = self.b_do[p];
            for unit in 0..hidden {
                sum += row[unit] * h[unit];
            }
            logits[p] = sum;
            probs[p] = sigmoid(sum);
        }
        Decoded {
            input,
            pre,
            hidden: h,
            logits,
            probs,
        }
    }

    /// Decode a latent vector for one class into pixel probabilities in `[0,1]`.
    pub fn decode(&self, z: &[f64], class_index: usize) -> Result<Vec<f64>> {
        self.validate()?;
        if z.len() != self.latent_dim {
            bail!("Expected latent vector of length {}", self.latent_dim);
        }
        if class_index >= self.n_classes() {
            bail!("class_index {class_index} is out of range");
        }
        if z.iter().any(|value| !value.is_finite()) {
            bail!("Latent vector contains non-finite values");
        }
        Ok(self.decode_from_latent(z, class_index).probs)
    }

    /// Deterministic reconstruction using the posterior mean.
    pub fn reconstruct(&self, x: &[f64], class_index: usize) -> Result<Vec<f64>> {
        self.validate()?;
        if x.len() != self.n_pixels() {
            bail!("Expected {} pixel values", self.n_pixels());
        }
        if class_index >= self.n_classes() {
            bail!("class_index {class_index} is out of range");
        }
        let encoded = self.encode(x, class_index);
        Ok(self.decode_from_latent(&encoded.mu, class_index).probs)
    }

    pub fn sample_latent(&self, seed: u64, count: usize) -> Vec<Vec<f64>> {
        let mut rng = StdRng::seed_from_u64(seed);
        (0..count)
            .map(|_| {
                (0..self.latent_dim)
                    .map(|_| sample_standard_normal(&mut rng))
                    .collect()
            })
            .collect()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VaeTrainConfig {
    pub epochs: usize,
    pub hidden_size: usize,
    pub latent_dim: usize,
    pub learning_rate: f64,
    pub beta: f64,
    pub batch_size: usize,
    pub seed: u64,
}

impl Default for VaeTrainConfig {
    fn default() -> Self {
        Self {
            epochs: 25,
            hidden_size: 48,
            latent_dim: 6,
            learning_rate: 0.01,
            beta: 0.02,
            batch_size: 16,
            seed: 42,
        }
    }
}

impl VaeTrainConfig {
    pub fn validate(&self) -> Result<()> {
        if self.epochs == 0 || self.epochs > 2000 {
            bail!("epochs must be between 1 and 2000");
        }
        if self.hidden_size == 0 || self.hidden_size > 256 {
            bail!("hidden_size must be between 1 and 256");
        }
        if self.latent_dim == 0 || self.latent_dim > 64 {
            bail!("latent_dim must be between 1 and 64");
        }
        if !self.learning_rate.is_finite() || !(1e-6..=0.1).contains(&self.learning_rate) {
            bail!("learning_rate must be between 0.000001 and 0.1");
        }
        if !self.beta.is_finite() || !(0.0..=10.0).contains(&self.beta) {
            bail!("beta must be between 0 and 10");
        }
        if self.batch_size == 0 || self.batch_size > 4096 {
            bail!("batch_size must be between 1 and 4096");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VaeEpochMetrics {
    pub epoch: usize,
    pub train_loss: f64,
    pub train_reconstruction_loss: f64,
    pub train_kl: f64,
    pub val_loss: f64,
    pub val_reconstruction_loss: f64,
    pub val_mse: f64,
    pub val_kl: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VaeMetadata {
    pub image_size: usize,
    pub classes: Vec<String>,
    pub hidden_size: usize,
    pub latent_dim: usize,
    pub epochs: usize,
    pub epochs_run: usize,
    pub learning_rate: f64,
    pub beta: f64,
    pub batch_size: usize,
    pub seed: u64,
    pub train_count: usize,
    pub val_count: usize,
    pub best_epoch: usize,
    pub best_val_loss: f64,
    pub final_train_loss: f64,
    pub final_val_loss: f64,
    pub final_val_mse: f64,
    pub final_val_kl: f64,
    pub feature_fingerprint: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VaeCheckpoint {
    pub format_version: u32,
    pub model_type: String,
    pub model: Vae,
    pub metadata: VaeMetadata,
}

impl VaeCheckpoint {
    pub fn save(&self, path: &Path) -> Result<()> {
        write_json(path, self)
    }

    pub fn load(path: &Path) -> Result<Self> {
        let checkpoint: Self = read_json(path)
            .with_context(|| format!("Cannot load image VAE checkpoint {}", path.display()))?;
        checkpoint.validate()?;
        Ok(checkpoint)
    }

    pub fn validate(&self) -> Result<()> {
        if self.format_version != 1 {
            bail!(
                "Unsupported image VAE checkpoint format_version {}",
                self.format_version
            );
        }
        if self.model_type != "image_vae" {
            bail!("Unexpected image VAE model_type '{}'", self.model_type);
        }
        self.model.validate()?;
        let metadata = &self.metadata;
        if metadata.image_size != self.model.image_size
            || metadata.hidden_size != self.model.hidden_size
            || metadata.latent_dim != self.model.latent_dim
            || metadata.classes != self.model.classes
            || metadata.epochs_run == 0
            || metadata.best_epoch == 0
            || metadata.best_epoch > metadata.epochs_run
            || !metadata.best_val_loss.is_finite()
            || !metadata.final_train_loss.is_finite()
            || !metadata.final_val_loss.is_finite()
            || !metadata.final_val_mse.is_finite()
            || !metadata.final_val_kl.is_finite()
            || metadata.final_val_kl < 0.0
        {
            bail!("Image VAE checkpoint metadata is inconsistent");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VaeTrainingReport {
    #[serde(flatten)]
    pub metadata: VaeMetadata,
    pub model_type: String,
    pub architecture: String,
    pub dataset: serde_json::Value,
    pub history: Vec<VaeEpochMetrics>,
    pub limitations: Vec<String>,
}

struct VaeGrads {
    w_eh: Vec<f64>,
    b_eh: Vec<f64>,
    w_em: Vec<f64>,
    b_em: Vec<f64>,
    w_ev: Vec<f64>,
    b_ev: Vec<f64>,
    w_dh: Vec<f64>,
    b_dh: Vec<f64>,
    w_do: Vec<f64>,
    b_do: Vec<f64>,
}

impl VaeGrads {
    fn zeros(model: &Vae) -> Self {
        Self {
            w_eh: vec![0.0; model.w_eh.len()],
            b_eh: vec![0.0; model.b_eh.len()],
            w_em: vec![0.0; model.w_em.len()],
            b_em: vec![0.0; model.b_em.len()],
            w_ev: vec![0.0; model.w_ev.len()],
            b_ev: vec![0.0; model.b_ev.len()],
            w_dh: vec![0.0; model.w_dh.len()],
            b_dh: vec![0.0; model.b_dh.len()],
            w_do: vec![0.0; model.w_do.len()],
            b_do: vec![0.0; model.b_do.len()],
        }
    }

    fn zero(&mut self) {
        self.w_eh.fill(0.0);
        self.b_eh.fill(0.0);
        self.w_em.fill(0.0);
        self.b_em.fill(0.0);
        self.w_ev.fill(0.0);
        self.b_ev.fill(0.0);
        self.w_dh.fill(0.0);
        self.b_dh.fill(0.0);
        self.w_do.fill(0.0);
        self.b_do.fill(0.0);
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct SampleLoss {
    loss: f64,
    reconstruction: f64,
    kl_mean: f64,
    mse: f64,
}

fn forward_backward(
    model: &Vae,
    x: &[f64],
    class_index: usize,
    beta: f64,
    eps: &[f64],
    grads: &mut VaeGrads,
) -> SampleLoss {
    let pixels = model.n_pixels();
    let hidden = model.hidden_size;
    let latent = model.latent_dim;
    let enc_in = model.enc_input_dim();
    let dec_in = model.dec_input_dim();

    let encoded = model.encode(x, class_index);
    let mut z = vec![0.0; latent];
    let mut exp_half_lv = vec![0.0; latent];
    for l in 0..latent {
        exp_half_lv[l] = (0.5 * encoded.logvar[l]).exp();
        z[l] = encoded.mu[l] + exp_half_lv[l] * eps[l];
    }
    let decoded = model.decode_from_latent(&z, class_index);

    let mut rec_sum = 0.0;
    let mut mse_sum = 0.0;
    let mut d_logits = vec![0.0; pixels];
    for p in 0..pixels {
        let logit = decoded.logits[p];
        let prob = decoded.probs[p];
        let target = x[p];
        rec_sum += softplus(logit) - target * logit;
        let diff = prob - target;
        mse_sum += diff * diff;
        d_logits[p] = diff / pixels as f64;
    }
    let reconstruction = rec_sum / pixels as f64;
    let mse = mse_sum / pixels as f64;

    let mut kl_sum = 0.0;
    for l in 0..latent {
        kl_sum += 1.0 + encoded.logvar[l] - encoded.mu[l] * encoded.mu[l] - encoded.logvar[l].exp();
    }
    let kl_total = -0.5 * kl_sum;
    let kl_mean = kl_total / latent as f64;
    let loss = reconstruction + beta * kl_mean;

    // Decoder backward.
    let mut d_dec_h = vec![0.0; hidden];
    for p in 0..pixels {
        let d_logit = d_logits[p];
        let row = &mut grads.w_do[p * hidden..(p + 1) * hidden];
        let weights = &model.w_do[p * hidden..(p + 1) * hidden];
        for unit in 0..hidden {
            row[unit] += d_logit * decoded.hidden[unit];
            d_dec_h[unit] += weights[unit] * d_logit;
        }
        grads.b_do[p] += d_logit;
    }
    let mut d_dec_pre = vec![0.0; hidden];
    for unit in 0..hidden {
        d_dec_pre[unit] = if decoded.pre[unit] > 0.0 {
            d_dec_h[unit]
        } else {
            0.0
        };
        if d_dec_pre[unit] != 0.0 {
            let row = &mut grads.w_dh[unit * dec_in..(unit + 1) * dec_in];
            for j in 0..dec_in {
                row[j] += d_dec_pre[unit] * decoded.input[j];
            }
        }
        grads.b_dh[unit] += d_dec_pre[unit];
    }
    let mut d_z = vec![0.0; latent];
    for l in 0..latent {
        let mut sum = 0.0;
        for unit in 0..hidden {
            sum += model.w_dh[unit * dec_in + l] * d_dec_pre[unit];
        }
        d_z[l] = sum;
    }

    // Reparameterization + KL backward.
    let mut d_mu = vec![0.0; latent];
    let mut d_lv_raw = vec![0.0; latent];
    for l in 0..latent {
        d_mu[l] = d_z[l] + beta * encoded.mu[l] / latent as f64;
        let d_lv = d_z[l] * eps[l] * 0.5 * exp_half_lv[l]
            + beta * 0.5 * (encoded.logvar[l].exp() - 1.0) / latent as f64;
        d_lv_raw[l] = if encoded.logvar_in_range[l] {
            d_lv
        } else {
            0.0
        };
    }

    // Encoder heads backward.
    let mut d_enc_h = vec![0.0; hidden];
    for l in 0..latent {
        let row_em = &mut grads.w_em[l * hidden..(l + 1) * hidden];
        let weights_em = &model.w_em[l * hidden..(l + 1) * hidden];
        let row_ev = &mut grads.w_ev[l * hidden..(l + 1) * hidden];
        let weights_ev = &model.w_ev[l * hidden..(l + 1) * hidden];
        for unit in 0..hidden {
            row_em[unit] += d_mu[l] * encoded.hidden[unit];
            row_ev[unit] += d_lv_raw[l] * encoded.hidden[unit];
            d_enc_h[unit] += weights_em[unit] * d_mu[l] + weights_ev[unit] * d_lv_raw[l];
        }
        grads.b_em[l] += d_mu[l];
        grads.b_ev[l] += d_lv_raw[l];
    }
    // Encoder first layer backward.
    for unit in 0..hidden {
        let d_pre = if encoded.pre[unit] > 0.0 {
            d_enc_h[unit]
        } else {
            0.0
        };
        if d_pre != 0.0 {
            let row = &mut grads.w_eh[unit * enc_in..(unit + 1) * enc_in];
            for j in 0..enc_in {
                row[j] += d_pre * encoded.input[j];
            }
        }
        grads.b_eh[unit] += d_pre;
    }

    SampleLoss {
        loss,
        reconstruction,
        kl_mean,
        mse,
    }
}

fn update_param(
    params: &mut [f64],
    grads: &mut [f64],
    slot: &mut AdamSlot,
    adam: &AdamConfig,
    step: usize,
    learning_rate: f64,
    inv_batch: f64,
) {
    for grad in grads.iter_mut() {
        *grad *= inv_batch;
    }
    slot.step(params, grads, adam, step, learning_rate);
}

fn evaluate_vae(model: &Vae, x: &Array2<f64>, y: &[usize], beta: f64) -> SampleLoss {
    if y.is_empty() {
        return SampleLoss::default();
    }
    let pixels = model.n_pixels();
    let latent = model.latent_dim;
    let mut total_loss = 0.0;
    let mut total_rec = 0.0;
    let mut total_kl = 0.0;
    let mut total_mse = 0.0;
    for (row, &label) in x.rows().into_iter().zip(y) {
        let sample = row.as_slice().expect("standard-layout feature row");
        let encoded = model.encode(sample, label);
        let decoded = model.decode_from_latent(&encoded.mu, label);
        let mut rec_sum = 0.0;
        let mut mse_sum = 0.0;
        for p in 0..pixels {
            rec_sum += softplus(decoded.logits[p]) - sample[p] * decoded.logits[p];
            let diff = decoded.probs[p] - sample[p];
            mse_sum += diff * diff;
        }
        let mut kl_sum = 0.0;
        for l in 0..latent {
            kl_sum +=
                1.0 + encoded.logvar[l] - encoded.mu[l] * encoded.mu[l] - encoded.logvar[l].exp();
        }
        let rec = rec_sum / pixels as f64;
        let kl = -0.5 * kl_sum / latent as f64;
        total_rec += rec;
        total_kl += kl;
        total_mse += mse_sum / pixels as f64;
        total_loss += rec + beta * kl;
    }
    let n = y.len() as f64;
    SampleLoss {
        loss: total_loss / n,
        reconstruction: total_rec / n,
        kl_mean: total_kl / n,
        mse: total_mse / n,
    }
}

pub fn train_vae(
    dataset: &ImageDataset,
    config: &VaeTrainConfig,
) -> Result<(VaeCheckpoint, VaeTrainingReport)> {
    config.validate()?;
    if dataset.train_count() == 0 || dataset.val_count() == 0 {
        bail!("image dataset has an empty train or validation split");
    }
    let mut model = Vae::new(
        dataset.image_size,
        dataset.classes.clone(),
        config.hidden_size,
        config.latent_dim,
        config.seed,
    )?;
    let mut grads = VaeGrads::zeros(&model);
    let adam = AdamConfig::default();
    let mut w_eh_opt = AdamSlot::new(model.w_eh.len());
    let mut b_eh_opt = AdamSlot::new(model.b_eh.len());
    let mut w_em_opt = AdamSlot::new(model.w_em.len());
    let mut b_em_opt = AdamSlot::new(model.b_em.len());
    let mut w_ev_opt = AdamSlot::new(model.w_ev.len());
    let mut b_ev_opt = AdamSlot::new(model.b_ev.len());
    let mut w_dh_opt = AdamSlot::new(model.w_dh.len());
    let mut b_dh_opt = AdamSlot::new(model.b_dh.len());
    let mut w_do_opt = AdamSlot::new(model.w_do.len());
    let mut b_do_opt = AdamSlot::new(model.b_do.len());

    let mut rng = StdRng::seed_from_u64(config.seed ^ 0xA076_1D64_78BD_642F);
    let mut history = Vec::with_capacity(config.epochs);
    let mut step = 0usize;
    let mut best_val_loss = f64::INFINITY;
    let mut best_epoch = 0usize;
    let mut best_model = model.clone();
    let mut epochs_run = 0usize;
    let mut last_train = SampleLoss::default();
    let mut final_val = SampleLoss::default();

    for epoch in 1..=config.epochs {
        let mut order: Vec<usize> = (0..dataset.train_count()).collect();
        order.shuffle(&mut rng);
        let mut epoch_loss = 0.0;
        let mut epoch_rec = 0.0;
        let mut epoch_kl = 0.0;
        let mut epoch_weight = 0usize;
        for batch in order.chunks(config.batch_size.min(dataset.train_count())) {
            grads.zero();
            let mut batch_loss = 0.0;
            let mut batch_rec = 0.0;
            let mut batch_kl = 0.0;
            for &index in batch {
                let row = dataset.train_x.row(index);
                let x = row.as_slice().expect("standard-layout feature row");
                let eps: Vec<f64> = (0..config.latent_dim)
                    .map(|_| sample_standard_normal(&mut rng))
                    .collect();
                let stats = forward_backward(
                    &model,
                    x,
                    dataset.train_y[index],
                    config.beta,
                    &eps,
                    &mut grads,
                );
                batch_loss += stats.loss;
                batch_rec += stats.reconstruction;
                batch_kl += stats.kl_mean;
            }
            let inv_batch = 1.0 / batch.len() as f64;
            step += 1;
            update_param(
                &mut model.w_eh,
                &mut grads.w_eh,
                &mut w_eh_opt,
                &adam,
                step,
                config.learning_rate,
                inv_batch,
            );
            update_param(
                &mut model.b_eh,
                &mut grads.b_eh,
                &mut b_eh_opt,
                &adam,
                step,
                config.learning_rate,
                inv_batch,
            );
            update_param(
                &mut model.w_em,
                &mut grads.w_em,
                &mut w_em_opt,
                &adam,
                step,
                config.learning_rate,
                inv_batch,
            );
            update_param(
                &mut model.b_em,
                &mut grads.b_em,
                &mut b_em_opt,
                &adam,
                step,
                config.learning_rate,
                inv_batch,
            );
            update_param(
                &mut model.w_ev,
                &mut grads.w_ev,
                &mut w_ev_opt,
                &adam,
                step,
                config.learning_rate,
                inv_batch,
            );
            update_param(
                &mut model.b_ev,
                &mut grads.b_ev,
                &mut b_ev_opt,
                &adam,
                step,
                config.learning_rate,
                inv_batch,
            );
            update_param(
                &mut model.w_dh,
                &mut grads.w_dh,
                &mut w_dh_opt,
                &adam,
                step,
                config.learning_rate,
                inv_batch,
            );
            update_param(
                &mut model.b_dh,
                &mut grads.b_dh,
                &mut b_dh_opt,
                &adam,
                step,
                config.learning_rate,
                inv_batch,
            );
            update_param(
                &mut model.w_do,
                &mut grads.w_do,
                &mut w_do_opt,
                &adam,
                step,
                config.learning_rate,
                inv_batch,
            );
            update_param(
                &mut model.b_do,
                &mut grads.b_do,
                &mut b_do_opt,
                &adam,
                step,
                config.learning_rate,
                inv_batch,
            );
            let batch_len = batch.len();
            epoch_loss += batch_loss;
            epoch_rec += batch_rec;
            epoch_kl += batch_kl;
            epoch_weight += batch_len;
        }
        let weight = epoch_weight.max(1) as f64;
        let val = evaluate_vae(&model, &dataset.val_x, &dataset.val_y, config.beta);
        last_train = SampleLoss {
            loss: epoch_loss / weight,
            reconstruction: epoch_rec / weight,
            kl_mean: epoch_kl / weight,
            mse: 0.0,
        };
        final_val = val;
        history.push(VaeEpochMetrics {
            epoch,
            train_loss: round6(last_train.loss),
            train_reconstruction_loss: round6(last_train.reconstruction),
            train_kl: round6(last_train.kl_mean),
            val_loss: round6(val.loss),
            val_reconstruction_loss: round6(val.reconstruction),
            val_mse: round6(val.mse),
            val_kl: round6(val.kl_mean),
        });
        epochs_run = epoch;
        if val.loss < best_val_loss {
            best_val_loss = val.loss;
            best_epoch = epoch;
            best_model = model.clone();
        }
    }

    let metadata = VaeMetadata {
        image_size: dataset.image_size,
        classes: dataset.classes.clone(),
        hidden_size: config.hidden_size,
        latent_dim: config.latent_dim,
        epochs: config.epochs,
        epochs_run,
        learning_rate: config.learning_rate,
        beta: config.beta,
        batch_size: config.batch_size,
        seed: config.seed,
        train_count: dataset.train_count(),
        val_count: dataset.val_count(),
        best_epoch,
        best_val_loss: round6(best_val_loss),
        final_train_loss: round6(last_train.loss),
        final_val_loss: round6(final_val.loss),
        final_val_mse: round6(final_val.mse),
        final_val_kl: round6(final_val.kl_mean),
        feature_fingerprint: dataset.feature_fingerprint.clone(),
    };
    let checkpoint = VaeCheckpoint {
        format_version: 1,
        model_type: "image_vae".to_string(),
        model: best_model,
        metadata: metadata.clone(),
    };
    checkpoint.validate()?;
    let report = VaeTrainingReport {
        metadata,
        model_type: "image_vae".to_string(),
        architecture: format!(
            "class-conditional VAE: grayscale {}x{} ({} pixels) + {} one-hot -> dense {} ReLU -> latent {} (mu/logvar) -> dense {} ReLU -> {} Bernoulli pixels",
            dataset.image_size,
            dataset.image_size,
            dataset.n_pixels(),
            dataset.class_count(),
            config.hidden_size,
            config.latent_dim,
            config.hidden_size,
            dataset.n_pixels()
        ),
        dataset: dataset.summary_json(),
        history,
        limitations: vec![
            "Tiny from-scratch MLP VAE on low-resolution grayscale pixels; samples are blurry and only learn the training folder's distribution."
                .to_string(),
            "No convolutional/U-Net encoder, perceptual loss, diffusion process, text conditioning or pretrained weights."
                .to_string(),
            "Generated files are real decoded pixel samples saved as PNG, but should be reviewed before any official use."
                .to_string(),
        ],
    };
    Ok((checkpoint, report))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn untrained_vae_decode_validates_shapes_and_class() {
        let model = Vae::new(8, vec!["a".into(), "b".into()], 4, 2, 1).unwrap();
        model.validate().unwrap();
        let image = model.decode(&[0.1, -0.2], 0).unwrap();
        assert_eq!(image.len(), 64);
        assert!(image.iter().all(|value| (0.0..=1.0).contains(value)));
        assert!(model.decode(&[0.1, -0.2], 2).is_err());
        assert!(model.decode(&[0.1], 0).is_err());
    }

    #[test]
    fn untrained_vae_reconstruct_returns_pixels() {
        let model = Vae::new(8, vec!["all".into()], 4, 2, 1).unwrap();
        let image = model.reconstruct(&[0.5; 64], 0).unwrap();
        assert_eq!(image.len(), 64);
        assert!(image.iter().all(|value| value.is_finite()));
    }
}

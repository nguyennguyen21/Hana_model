//! From-scratch image classifier: a one-hidden-layer ReLU MLP over downsampled
//! RGB or legacy grayscale pixels, trained with mini-batch Adam.

use std::path::Path;

use anyhow::{bail, Context, Result};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

use crate::utils::io::{read_json, write_json};
use crate::utils::{round6, sample_standard_normal};

use super::dataset::ImageDataset;
use super::decode::{decode_grayscale_features, decode_rgb_features};
use super::inspect::ImageLimits;
use super::optim::{AdamConfig, AdamSlot};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageClassifier {
    pub image_size: usize,
    #[serde(default = "default_input_channels")]
    pub input_channels: usize,
    pub classes: Vec<String>,
    pub hidden_size: usize,
    /// Row-major `[hidden][input]` weights.
    pub w1: Vec<f64>,
    pub b1: Vec<f64>,
    /// Row-major `[classes][hidden]` weights.
    pub w2: Vec<f64>,
    pub b2: Vec<f64>,
}

impl ImageClassifier {
    pub fn new(
        image_size: usize,
        classes: Vec<String>,
        hidden_size: usize,
        seed: u64,
    ) -> Result<Self> {
        if !(8..=64).contains(&image_size) {
            bail!("image_size must be between 8 and 64 pixels");
        }
        if classes.len() < 2 || classes.len() > 256 {
            bail!("image classification needs between 2 and 256 classes");
        }
        if classes.iter().any(|name| name.trim().is_empty()) {
            bail!("image class names must not be empty");
        }
        if hidden_size == 0 || hidden_size > 512 {
            bail!("hidden_size must be between 1 and 512");
        }
        Self::new_with_channels(image_size, 1, classes, hidden_size, seed)
    }

    pub fn new_with_channels(
        image_size: usize,
        input_channels: usize,
        classes: Vec<String>,
        hidden_size: usize,
        seed: u64,
    ) -> Result<Self> {
        if !matches!(input_channels, 1 | 3) {
            bail!("input_channels must be 1 (grayscale) or 3 (RGB)");
        }
        let input = image_size * image_size * input_channels;
        let mut rng = StdRng::seed_from_u64(seed);
        let w1_scale = (2.0 / input as f64).sqrt();
        let w2_scale = (1.0 / hidden_size as f64).sqrt();
        let mut w1 = vec![0.0; hidden_size * input];
        for value in &mut w1 {
            *value = sample_standard_normal(&mut rng) * w1_scale;
        }
        let mut w2 = vec![0.0; classes.len() * hidden_size];
        for value in &mut w2 {
            *value = sample_standard_normal(&mut rng) * w2_scale;
        }
        let class_count = classes.len();
        Ok(Self {
            image_size,
            input_channels,
            classes,
            hidden_size,
            w1,
            b1: vec![0.0; hidden_size],
            w2,
            b2: vec![0.0; class_count],
        })
    }

    pub fn n_pixels(&self) -> usize {
        self.image_size * self.image_size * self.input_channels
    }

    pub fn n_classes(&self) -> usize {
        self.classes.len()
    }

    pub fn validate(&self) -> Result<()> {
        if !(8..=64).contains(&self.image_size) {
            bail!("classifier image_size is out of range");
        }
        if !matches!(self.input_channels, 1 | 3) {
            bail!("classifier input_channels must be 1 or 3");
        }
        if self.classes.len() < 2 || self.classes.len() > 256 {
            bail!("classifier class count is out of range");
        }
        if self.hidden_size == 0 || self.hidden_size > 512 {
            bail!("classifier hidden_size is out of range");
        }
        let input = self.n_pixels();
        if self.w1.len() != self.hidden_size * input
            || self.b1.len() != self.hidden_size
            || self.w2.len() != self.classes.len() * self.hidden_size
            || self.b2.len() != self.classes.len()
        {
            bail!("classifier weight shapes do not match its architecture");
        }
        if self
            .w1
            .iter()
            .chain(self.b1.iter())
            .chain(self.w2.iter())
            .chain(self.b2.iter())
            .any(|value| !value.is_finite())
        {
            bail!("classifier contains non-finite weights");
        }
        Ok(())
    }

    fn forward_one(&self, x: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let input = self.n_pixels();
        let hidden = self.hidden_size;
        let classes = self.n_classes();
        let mut pre = vec![0.0; hidden];
        let mut activated = vec![0.0; hidden];
        for h in 0..hidden {
            let row = &self.w1[h * input..(h + 1) * input];
            let mut sum = self.b1[h];
            for i in 0..input {
                sum += row[i] * x[i];
            }
            pre[h] = sum;
            activated[h] = if sum > 0.0 { sum } else { 0.0 };
        }
        let mut logits = vec![0.0; classes];
        let mut max_logit = f64::NEG_INFINITY;
        for c in 0..classes {
            let row = &self.w2[c * hidden..(c + 1) * hidden];
            let mut sum = self.b2[c];
            for h in 0..hidden {
                sum += row[h] * activated[h];
            }
            logits[c] = sum;
            if sum > max_logit {
                max_logit = sum;
            }
        }
        let mut exp_sum = 0.0;
        for value in &mut logits {
            *value = (*value - max_logit).exp();
            exp_sum += *value;
        }
        let probs: Vec<f64> = logits.into_iter().map(|value| value / exp_sum).collect();
        (pre, activated, probs)
    }

    pub fn predict_proba(&self, pixels: &[f64]) -> Result<Vec<f64>> {
        self.validate()?;
        if pixels.len() != self.n_pixels() {
            bail!(
                "Expected {} pixel features for a {}x{} image, got {}",
                self.n_pixels(),
                self.image_size,
                self.image_size,
                pixels.len()
            );
        }
        if pixels.iter().any(|value| !value.is_finite()) {
            bail!("Image features contain non-finite values");
        }
        Ok(self.forward_one(pixels).2)
    }

    pub fn predict(&self, pixels: &[f64]) -> Result<usize> {
        let probs = self.predict_proba(pixels)?;
        Ok(argmax(&probs))
    }
}

fn argmax(values: &[f64]) -> usize {
    let mut best = 0usize;
    for (index, value) in values.iter().enumerate().skip(1) {
        if *value > values[best] {
            best = index;
        }
    }
    best
}

fn evaluate(model: &ImageClassifier, x: &ndarray::Array2<f64>, y: &[usize]) -> (f64, f64) {
    if y.is_empty() {
        return (0.0, 0.0);
    }
    let mut loss = 0.0;
    let mut correct = 0usize;
    for (row, &target) in x.rows().into_iter().zip(y) {
        let pixels = row.as_slice().expect("standard-layout feature row");
        let probs = model.forward_one(pixels).2;
        loss -= probs[target].clamp(1e-12, 1.0).ln();
        if argmax(&probs) == target {
            correct += 1;
        }
    }
    (loss / y.len() as f64, correct as f64 / y.len() as f64)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageClassifierConfig {
    pub epochs: usize,
    pub hidden_size: usize,
    pub learning_rate: f64,
    pub batch_size: usize,
    pub l2: f64,
    pub seed: u64,
    /// Random horizontal flip + brightness jitter on training samples only.
    #[serde(default)]
    pub augment: bool,
}

impl Default for ImageClassifierConfig {
    fn default() -> Self {
        Self {
            epochs: 25,
            hidden_size: 32,
            learning_rate: 0.01,
            batch_size: 16,
            l2: 1e-4,
            seed: 42,
            augment: false,
        }
    }
}

/// One augmented copy of a feature vector: optional horizontal flip within
/// each channel plane (row-major per plane) plus a brightness scale in
/// [0.85, 1.15], clamped to [0, 1]. Grayscale uses a single plane.
fn augment_sample(x: &[f64], channels: usize, size: usize, rng: &mut StdRng) -> Vec<f64> {
    let mut out = x.to_vec();
    if rng.gen_bool(0.5) {
        let plane = size * size;
        for channel in 0..channels {
            for row in 0..size {
                for col in 0..size {
                    let src = channel * plane + row * size + col;
                    let dst = channel * plane + row * size + (size - 1 - col);
                    if src < x.len() && dst < out.len() {
                        out[dst] = x[src];
                    }
                }
            }
        }
    }
    let scale = rng.gen_range(0.85..=1.15);
    for value in &mut out {
        *value = (*value * scale).clamp(0.0, 1.0);
    }
    out
}

impl ImageClassifierConfig {
    pub fn validate(&self) -> Result<()> {
        if self.epochs == 0 || self.epochs > 1000 {
            bail!("epochs must be between 1 and 1000");
        }
        if self.hidden_size == 0 || self.hidden_size > 512 {
            bail!("hidden_size must be between 1 and 512");
        }
        if !self.learning_rate.is_finite() || !(1e-6..=1.0).contains(&self.learning_rate) {
            bail!("learning_rate must be between 0.000001 and 1.0");
        }
        if self.batch_size == 0 || self.batch_size > 4096 {
            bail!("batch_size must be between 1 and 4096");
        }
        if !self.l2.is_finite() || !(0.0..=1.0).contains(&self.l2) {
            bail!("l2 must be between 0 and 1");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageEpochMetrics {
    pub epoch: usize,
    pub train_loss: f64,
    pub train_accuracy: f64,
    pub val_loss: f64,
    pub val_accuracy: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageClassifierMetadata {
    pub image_size: usize,
    #[serde(default = "default_input_channels")]
    pub input_channels: usize,
    pub classes: Vec<String>,
    pub hidden_size: usize,
    pub train_count: usize,
    pub val_count: usize,
    pub epochs: usize,
    pub epochs_run: usize,
    pub learning_rate: f64,
    pub batch_size: usize,
    pub l2: f64,
    pub seed: u64,
    pub best_epoch: usize,
    pub train_accuracy: f64,
    pub best_val_loss: f64,
    pub best_val_accuracy: f64,
    pub feature_fingerprint: String,
    #[serde(default)]
    pub augment: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageClassifierCheckpoint {
    pub format_version: u32,
    pub model_type: String,
    pub model: ImageClassifier,
    pub metadata: ImageClassifierMetadata,
}

impl ImageClassifierCheckpoint {
    pub fn save(&self, path: &Path) -> Result<()> {
        write_json(path, self)
    }

    pub fn load(path: &Path) -> Result<Self> {
        let checkpoint: Self = read_json(path).with_context(|| {
            format!("Cannot load image classifier checkpoint {}", path.display())
        })?;
        checkpoint.validate()?;
        Ok(checkpoint)
    }

    pub fn validate(&self) -> Result<()> {
        if self.format_version != 1 {
            bail!(
                "Unsupported image classifier checkpoint format_version {}",
                self.format_version
            );
        }
        if self.model_type != "image_mlp_classifier" {
            bail!(
                "Unexpected image classifier model_type '{}'",
                self.model_type
            );
        }
        self.model.validate()?;
        if self.metadata.image_size != self.model.image_size
            || self.metadata.input_channels != self.model.input_channels
            || self.metadata.hidden_size != self.model.hidden_size
            || self.metadata.classes != self.model.classes
            || self.metadata.classes.len() < 2
            || self.metadata.epochs_run == 0
            || self.metadata.best_epoch == 0
            || self.metadata.best_epoch > self.metadata.epochs_run
            || !self.metadata.best_val_loss.is_finite()
            || !(0.0..=1.0).contains(&self.metadata.best_val_accuracy)
        {
            bail!("Image classifier checkpoint metadata is inconsistent");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageTrainingReport {
    #[serde(flatten)]
    pub metadata: ImageClassifierMetadata,
    pub model_type: String,
    pub architecture: String,
    pub dataset: serde_json::Value,
    pub history: Vec<ImageEpochMetrics>,
    pub limitations: Vec<String>,
}

pub fn train_image_classifier(
    dataset: &ImageDataset,
    config: &ImageClassifierConfig,
) -> Result<(ImageClassifierCheckpoint, ImageTrainingReport)> {
    config.validate()?;
    if dataset.class_count() < 2 || dataset.class_count() > 256 {
        bail!("image classification needs between 2 and 256 classes");
    }
    if dataset.train_count() == 0 || dataset.val_count() == 0 {
        bail!("image dataset has an empty train or validation split");
    }
    let mut model = ImageClassifier::new_with_channels(
        dataset.image_size,
        dataset.channels,
        dataset.classes.clone(),
        config.hidden_size,
        config.seed,
    )?;
    let input = model.n_pixels();
    let hidden = model.hidden_size;
    let classes = model.n_classes();

    let adam = AdamConfig::default();
    let mut w1_opt = AdamSlot::new(model.w1.len());
    let mut b1_opt = AdamSlot::new(model.b1.len());
    let mut w2_opt = AdamSlot::new(model.w2.len());
    let mut b2_opt = AdamSlot::new(model.b2.len());
    let mut grad_w1 = vec![0.0; model.w1.len()];
    let mut grad_b1 = vec![0.0; model.b1.len()];
    let mut grad_w2 = vec![0.0; model.w2.len()];
    let mut grad_b2 = vec![0.0; model.b2.len()];

    let mut rng = StdRng::seed_from_u64(config.seed ^ 0x9E37_79B9_7F4A_7C15);
    let mut history = Vec::with_capacity(config.epochs);
    let mut step = 0usize;
    let mut best_val_loss = f64::INFINITY;
    let mut best_val_accuracy = 0.0;
    let mut best_train_accuracy = 0.0;
    let mut best_epoch = 0usize;
    let mut best_model = model.clone();
    let mut epochs_run = 0usize;

    for epoch in 1..=config.epochs {
        let mut order: Vec<usize> = (0..dataset.train_count()).collect();
        order.shuffle(&mut rng);
        for batch in order.chunks(config.batch_size.min(dataset.train_count())) {
            grad_w1.fill(0.0);
            grad_b1.fill(0.0);
            grad_w2.fill(0.0);
            grad_b2.fill(0.0);
            for &index in batch {
                let row = dataset.train_x.row(index);
                let row_slice = row.as_slice().expect("standard-layout feature row");
                let mut augmented = Vec::new();
                let x: &[f64] = if config.augment {
                    augmented = augment_sample(
                        row_slice,
                        dataset.channels,
                        dataset.image_size,
                        &mut rng,
                    );
                    &augmented
                } else {
                    row_slice
                };
                let target = dataset.train_y[index];
                let (pre, activated, probs) = model.forward_one(x);
                let mut dz2 = vec![0.0; classes];
                for c in 0..classes {
                    dz2[c] = probs[c] - if c == target { 1.0 } else { 0.0 };
                }
                let mut da1 = vec![0.0; hidden];
                for c in 0..classes {
                    let grad = dz2[c];
                    let row = &mut grad_w2[c * hidden..(c + 1) * hidden];
                    let weights = &model.w2[c * hidden..(c + 1) * hidden];
                    for h in 0..hidden {
                        row[h] += grad * activated[h];
                        da1[h] += weights[h] * grad;
                    }
                    grad_b2[c] += grad;
                }
                for h in 0..hidden {
                    let dz1 = if pre[h] > 0.0 { da1[h] } else { 0.0 };
                    if dz1 == 0.0 {
                        continue;
                    }
                    let row = &mut grad_w1[h * input..(h + 1) * input];
                    for i in 0..input {
                        row[i] += dz1 * x[i];
                    }
                    grad_b1[h] += dz1;
                }
            }
            let inv_batch = 1.0 / batch.len() as f64;
            for (grad, weight) in grad_w1.iter_mut().zip(&model.w1) {
                *grad = *grad * inv_batch + config.l2 * weight;
            }
            for grad in &mut grad_b1 {
                *grad *= inv_batch;
            }
            for (grad, weight) in grad_w2.iter_mut().zip(&model.w2) {
                *grad = *grad * inv_batch + config.l2 * weight;
            }
            for grad in &mut grad_b2 {
                *grad *= inv_batch;
            }
            step += 1;
            w1_opt.step(&mut model.w1, &grad_w1, &adam, step, config.learning_rate);
            b1_opt.step(&mut model.b1, &grad_b1, &adam, step, config.learning_rate);
            w2_opt.step(&mut model.w2, &grad_w2, &adam, step, config.learning_rate);
            b2_opt.step(&mut model.b2, &grad_b2, &adam, step, config.learning_rate);
        }

        let (train_loss, train_accuracy) = evaluate(&model, &dataset.train_x, &dataset.train_y);
        let (val_loss, val_accuracy) = evaluate(&model, &dataset.val_x, &dataset.val_y);
        history.push(ImageEpochMetrics {
            epoch,
            train_loss: round6(train_loss),
            train_accuracy: round6(train_accuracy),
            val_loss: round6(val_loss),
            val_accuracy: round6(val_accuracy),
        });
        epochs_run = epoch;
        if val_loss < best_val_loss {
            best_val_loss = val_loss;
            best_val_accuracy = val_accuracy;
            best_train_accuracy = train_accuracy;
            best_epoch = epoch;
            best_model = model.clone();
        }
    }

    let metadata = ImageClassifierMetadata {
        image_size: dataset.image_size,
        input_channels: dataset.channels,
        classes: dataset.classes.clone(),
        hidden_size: config.hidden_size,
        train_count: dataset.train_count(),
        val_count: dataset.val_count(),
        epochs: config.epochs,
        epochs_run,
        learning_rate: config.learning_rate,
        batch_size: config.batch_size,
        l2: config.l2,
        seed: config.seed,
        augment: config.augment,
        best_epoch,
        train_accuracy: round6(best_train_accuracy),
        best_val_loss: round6(best_val_loss),
        best_val_accuracy: round6(best_val_accuracy),
        feature_fingerprint: dataset.feature_fingerprint.clone(),
    };
    let checkpoint = ImageClassifierCheckpoint {
        format_version: 1,
        model_type: "image_mlp_classifier".to_string(),
        model: best_model,
        metadata: metadata.clone(),
    };
    checkpoint.validate()?;
    let report = ImageTrainingReport {
        metadata,
        model_type: "image_mlp_classifier".to_string(),
        architecture: format!(
            "{} {}x{} ({} inputs) -> dense {} ReLU -> softmax {}",
            if dataset.channels == 3 { "RGB" } else { "grayscale" },
            dataset.image_size,
            dataset.image_size,
            dataset.n_pixels(),
            config.hidden_size,
            dataset.class_count()
        ),
        dataset: dataset.summary_json(),
        history,
        limitations: vec![
            "Small supervised MLP over downsampled RGB/grayscale pixels; not a CNN or pretrained vision model."
                .to_string(),
            "Reports validation accuracy on a small seeded split; use a held-out real dataset before trusting quality."
                .to_string(),
        ],
    };
    Ok((checkpoint, report))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassScore {
    pub class: String,
    pub probability: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageClassification {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    pub predicted_class: String,
    pub predicted_index: usize,
    pub confidence: f64,
    pub probabilities: Vec<ClassScore>,
}

pub fn classify_pixels(
    checkpoint: &ImageClassifierCheckpoint,
    pixels: &[f64],
    path: Option<String>,
) -> Result<ImageClassification> {
    checkpoint.validate()?;
    let probs = checkpoint.model.predict_proba(pixels)?;
    let index = argmax(&probs);
    let probabilities = checkpoint
        .model
        .classes
        .iter()
        .zip(&probs)
        .map(|(class, probability)| ClassScore {
            class: class.clone(),
            probability: round6(*probability),
        })
        .collect();
    Ok(ImageClassification {
        path,
        predicted_class: checkpoint.model.classes[index].clone(),
        predicted_index: index,
        confidence: round6(probs[index]),
        probabilities,
    })
}

pub fn classify_image(
    checkpoint: &ImageClassifierCheckpoint,
    path: &Path,
    limits: ImageLimits,
) -> Result<ImageClassification> {
    checkpoint.validate()?;
    let pixels = if checkpoint.model.input_channels == 3 {
        decode_rgb_features(path, limits, checkpoint.model.image_size)?
    } else {
        decode_grayscale_features(path, limits, checkpoint.model.image_size)?
    };
    classify_pixels(checkpoint, &pixels, Some(path.display().to_string()))
}

fn default_input_channels() -> usize {
    1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_classifier_validates_its_shapes() {
        let model = ImageClassifier::new(8, vec!["a".into(), "b".into()], 4, 1).unwrap();
        model.validate().unwrap();
        let mut broken = model.clone();
        broken.w1.pop();
        assert!(broken.validate().is_err());
        assert!(ImageClassifier::new(8, vec!["only".into()], 4, 1).is_err());
    }

    #[test]
    fn rgb_classifier_uses_three_input_planes() {
        let model =
            ImageClassifier::new_with_channels(8, 3, vec!["red".into(), "blue".into()], 4, 7)
                .unwrap();
        assert_eq!(model.n_pixels(), 8 * 8 * 3);
        model.validate().unwrap();
        assert!(model.predict_proba(&vec![0.5; 8 * 8]).is_err());
        assert!(model.predict_proba(&vec![0.5; 8 * 8 * 3]).is_ok());
    }
}

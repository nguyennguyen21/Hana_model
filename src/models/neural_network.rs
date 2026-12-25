//! Fully-connected neural network (MLP) classifier trained with backpropagation.

use anyhow::{bail, Result};
use ndarray::{Array1, Array2, ArrayView2};
use rand::rngs::StdRng;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};

use crate::models::classifier::{cross_entropy, validate_xy, Classifier, GradientClassifier};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Activation {
    #[default]
    Relu,
    Tanh,
}

impl Activation {
    fn apply(&self, z: Array2<f64>) -> Array2<f64> {
        match self {
            Activation::Relu => z.mapv(|value| value.max(0.0)),
            Activation::Tanh => z.mapv(|value| value.tanh()),
        }
    }

    fn derivative_from_output(&self, activated: &Array2<f64>) -> Array2<f64> {
        match self {
            Activation::Relu => activated.mapv(|value| if value > 0.0 { 1.0 } else { 0.0 }),
            Activation::Tanh => activated.mapv(|value| 1.0 - value * value),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DenseLayer {
    /// Shape `(in_features, out_features)`.
    pub weights: Array2<f64>,
    pub bias: Array1<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeuralNetwork {
    pub layers: Vec<DenseLayer>,
    pub activation: Activation,
    pub l2: f64,
    pub n_features: usize,
    pub n_classes: usize,
}

fn softmax_rows(mut logits: Array2<f64>) -> Array2<f64> {
    for mut row in logits.rows_mut() {
        let mut max_value = f64::NEG_INFINITY;
        for value in row.iter() {
            if *value > max_value {
                max_value = *value;
            }
        }
        let mut sum = 0.0;
        for value in row.iter_mut() {
            *value = (*value - max_value).exp();
            sum += *value;
        }
        for value in row.iter_mut() {
            *value /= sum;
        }
    }
    logits
}

impl NeuralNetwork {
    pub fn init(
        n_features: usize,
        hidden_layers: &[usize],
        n_classes: usize,
        activation: Activation,
        l2: f64,
        seed: u64,
    ) -> Result<Self> {
        if n_features == 0 || n_classes < 2 {
            bail!("Need n_features >= 1 and n_classes >= 2");
        }
        if hidden_layers.iter().any(|&size| size == 0) {
            bail!("Hidden layer sizes must be >= 1");
        }
        let mut dims = Vec::with_capacity(hidden_layers.len() + 2);
        dims.push(n_features);
        dims.extend_from_slice(hidden_layers);
        dims.push(n_classes);

        let mut rng = StdRng::seed_from_u64(seed);
        let mut layers = Vec::with_capacity(dims.len() - 1);
        for pair in dims.windows(2) {
            let (input, output) = (pair[0], pair[1]);
            let scale = match activation {
                Activation::Relu => (2.0 / input as f64).sqrt(),
                Activation::Tanh => (1.0 / input as f64).sqrt(),
            };
            // Box-Muller normal samples for Xavier/He-style initialization.
            let mut weights = Array2::zeros((input, output));
            for value in weights.iter_mut() {
                *value = crate::utils::sample_standard_normal(&mut rng) * scale;
            }
            layers.push(DenseLayer {
                weights,
                bias: Array1::zeros(output),
            });
        }
        Ok(Self {
            layers,
            activation,
            l2,
            n_features,
            n_classes,
        })
    }

    pub fn hidden_sizes(&self) -> Vec<usize> {
        if self.layers.len() <= 1 {
            Vec::new()
        } else {
            self.layers[..self.layers.len() - 1]
                .iter()
                .map(|layer| layer.weights.ncols())
                .collect()
        }
    }

    fn forward(&self, x: ArrayView2<'_, f64>) -> Result<(Array2<f64>, Vec<Array2<f64>>)> {
        if x.ncols() != self.n_features {
            bail!("Expected 2D input with {} features", self.n_features);
        }
        let mut activations = Vec::with_capacity(self.layers.len() + 1);
        activations.push(x.to_owned());
        let mut current = x.to_owned();
        let last = self.layers.len() - 1;
        for (index, layer) in self.layers.iter().enumerate() {
            let mut z = current.dot(&layer.weights);
            for row in 0..z.nrows() {
                for col in 0..z.ncols() {
                    z[[row, col]] += layer.bias[col];
                }
            }
            current = if index == last {
                softmax_rows(z)
            } else {
                self.activation.apply(z)
            };
            activations.push(current.clone());
        }
        Ok((current, activations))
    }

    pub fn loss(&self, x: ArrayView2<'_, f64>, y: &[usize]) -> Result<f64> {
        validate_xy(self.n_features, self.n_classes, x, y)?;
        let (probs, _) = self.forward(x)?;
        let reg = 0.5
            * self.l2
            * self
                .layers
                .iter()
                .map(|layer| layer.weights.iter().map(|value| value * value).sum::<f64>())
                .sum::<f64>();
        Ok(cross_entropy(&probs, y) + reg)
    }
}

impl Classifier for NeuralNetwork {
    fn n_features(&self) -> usize {
        self.n_features
    }

    fn n_classes(&self) -> usize {
        self.n_classes
    }

    fn predict_proba(&self, x: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        let (probs, _) = self.forward(x)?;
        Ok(probs)
    }

    fn loss(&self, x: ArrayView2<'_, f64>, y: &[usize]) -> Result<f64> {
        NeuralNetwork::loss(self, x, y)
    }
}

impl GradientClassifier for NeuralNetwork {
    fn update(&mut self, x: ArrayView2<'_, f64>, y: &[usize], lr: f64) -> Result<()> {
        validate_xy(self.n_features, self.n_classes, x, y)?;
        let n = x.nrows() as f64;
        let (probs, activations) = self.forward(x)?;

        // Output layer error: (probs - one_hot) / batch_size.
        let mut delta = probs;
        for (row, &label) in y.iter().enumerate() {
            delta[[row, label]] -= 1.0;
        }
        delta.mapv_inplace(|value| value / n);

        for layer_index in (0..self.layers.len()).rev() {
            let input_activation = &activations[layer_index];
            let mut grad_w = input_activation.t().dot(&delta);
            let old_weights = self.layers[layer_index].weights.clone();
            for row in 0..grad_w.nrows() {
                for col in 0..grad_w.ncols() {
                    grad_w[[row, col]] += self.l2 * old_weights[[row, col]];
                }
            }
            let grad_b = delta.sum_axis(ndarray::Axis(0));

            if layer_index > 0 {
                let weights_t = old_weights.t().to_owned();
                let mut prev_delta = delta.dot(&weights_t);
                let prev_activation = &activations[layer_index];
                let derivative = self.activation.derivative_from_output(prev_activation);
                prev_delta *= &derivative;
                delta = prev_delta;
            }

            let layer = &mut self.layers[layer_index];
            for (weight, grad) in layer.weights.iter_mut().zip(grad_w.iter()) {
                *weight -= lr * *grad;
            }
            for (bias, grad) in layer.bias.iter_mut().zip(grad_b.iter()) {
                *bias -= lr * *grad;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mlp_learns_xor_like_clusters() {
        let mut rows = Vec::new();
        let mut labels = Vec::new();
        for i in 0..120 {
            let (a, b) = match i % 4 {
                0 => (-1.5, -1.5),
                1 => (-1.5, 1.5),
                2 => (1.5, -1.5),
                _ => (1.5, 1.5),
            };
            let jitter = (i / 4) as f64 * 0.01;
            rows.push(a + jitter);
            rows.push(b - jitter);
            labels.push(if (a < 0.0) == (b < 0.0) { 0 } else { 1 });
        }
        let x = Array2::from_shape_vec((120, 2), rows).unwrap();
        let mut net = NeuralNetwork::init(2, &[8], 2, Activation::Relu, 0.0001, 7).unwrap();
        for _ in 0..150 {
            net.update(x.view(), &labels, 0.3).unwrap();
        }
        let predictions = net.predict(x.view()).unwrap();
        let accuracy = predictions
            .iter()
            .zip(&labels)
            .filter(|(pred, target)| pred == target)
            .count() as f64
            / labels.len() as f64;
        assert!(accuracy > 0.9, "accuracy {accuracy}");
        let probs = net.predict_proba(x.view()).unwrap();
        for row in 0..probs.nrows() {
            let sum: f64 = probs.row(row).iter().sum();
            assert!((sum - 1.0).abs() < 1e-9);
        }
        assert_eq!(net.hidden_sizes(), vec![8]);
    }
}

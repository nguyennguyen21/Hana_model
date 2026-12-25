//! Linear Support Vector Machine (one-vs-rest) trained with mini-batch subgradient descent.
//!
//! Probabilities are a normalized sigmoid over the one-vs-rest decision scores; they are
//! useful for ranking and API output but are not calibrated probabilities.

use anyhow::{bail, Result};
use ndarray::{Array1, Array2, ArrayView2};
use serde::{Deserialize, Serialize};

use crate::models::classifier::{
    small_random_weights, validate_xy, Classifier, GradientClassifier,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Svm {
    /// One weight vector per class, shape `(n_classes, n_features)`.
    pub weights: Array2<f64>,
    pub biases: Array1<f64>,
    pub l2: f64,
    pub n_features: usize,
    pub n_classes: usize,
}

fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

impl Svm {
    pub fn init(n_features: usize, n_classes: usize, l2: f64, seed: u64) -> Result<Self> {
        if n_features == 0 || n_classes < 2 {
            bail!("Need n_features >= 1 and n_classes >= 2");
        }
        let weights = small_random_weights((n_classes, n_features), seed, 0.01);
        Ok(Self {
            weights,
            biases: Array1::zeros(n_classes),
            l2,
            n_features,
            n_classes,
        })
    }

    pub fn decision_function(&self, x: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        if x.ncols() != self.n_features {
            bail!("Expected 2D input with {} features", self.n_features);
        }
        let mut scores = x.dot(&self.weights.t());
        for row in 0..scores.nrows() {
            for class in 0..self.n_classes {
                scores[[row, class]] += self.biases[class];
            }
        }
        Ok(scores)
    }

    pub fn loss(&self, x: ArrayView2<'_, f64>, y: &[usize]) -> Result<f64> {
        validate_xy(self.n_features, self.n_classes, x, y)?;
        let scores = self.decision_function(x)?;
        let mut hinge = 0.0;
        for (row, &label) in y.iter().enumerate() {
            for class in 0..self.n_classes {
                let sign = if label == class { 1.0 } else { -1.0 };
                hinge += (1.0 - sign * scores[[row, class]]).max(0.0);
            }
        }
        hinge /= (x.nrows() * self.n_classes) as f64;
        let reg = 0.5 * self.l2 * self.weights.iter().map(|value| value * value).sum::<f64>();
        Ok(hinge + reg)
    }
}

impl Classifier for Svm {
    fn n_features(&self) -> usize {
        self.n_features
    }

    fn n_classes(&self) -> usize {
        self.n_classes
    }

    fn predict_proba(&self, x: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        let scores = self.decision_function(x)?;
        let mut out: Array2<f64> = Array2::zeros(scores.dim());
        for row in 0..scores.nrows() {
            let mut sum = 0.0;
            for class in 0..self.n_classes {
                let p = sigmoid(scores[[row, class]]);
                out[[row, class]] = p;
                sum += p;
            }
            if sum > 0.0 {
                for class in 0..self.n_classes {
                    out[[row, class]] /= sum;
                }
            }
        }
        Ok(out)
    }

    fn loss(&self, x: ArrayView2<'_, f64>, y: &[usize]) -> Result<f64> {
        Svm::loss(self, x, y)
    }
}

impl GradientClassifier for Svm {
    fn update(&mut self, x: ArrayView2<'_, f64>, y: &[usize], lr: f64) -> Result<()> {
        validate_xy(self.n_features, self.n_classes, x, y)?;
        let scores = self.decision_function(x)?;
        let n = x.nrows() as f64;
        let mut grad_w: Array2<f64> = self.weights.mapv(|value| self.l2 * value);
        let mut grad_b: Array1<f64> = Array1::zeros(self.n_classes);
        for (row, &label) in y.iter().enumerate() {
            for class in 0..self.n_classes {
                let sign = if label == class { 1.0 } else { -1.0 };
                if sign * scores[[row, class]] < 1.0 {
                    for feature in 0..self.n_features {
                        grad_w[[class, feature]] -= sign * x[[row, feature]] / n;
                    }
                    grad_b[class] -= sign / n;
                }
            }
        }
        for class in 0..self.n_classes {
            for feature in 0..self.n_features {
                self.weights[[class, feature]] -= lr * grad_w[[class, feature]];
            }
            self.biases[class] -= lr * grad_b[class];
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linearly_separable_data_is_classified() {
        let mut rows = Vec::new();
        let mut labels = Vec::new();
        for i in 0..40 {
            let label = i % 2;
            let base = if label == 0 { -2.0 } else { 2.0 };
            rows.push(base + (i % 5) as f64 * 0.1);
            rows.push(base * 0.5 - (i % 3) as f64 * 0.1);
            labels.push(label);
        }
        let x = Array2::from_shape_vec((40, 2), rows).unwrap();
        let mut model = Svm::init(2, 2, 0.001, 1).unwrap();
        for _ in 0..200 {
            model.update(x.view(), &labels, 0.1).unwrap();
        }
        let accuracy = model
            .predict(x.view())
            .unwrap()
            .iter()
            .zip(&labels)
            .filter(|(p, y)| p == y)
            .count();
        assert_eq!(accuracy, 40);
        let probs = model.predict_proba(x.view()).unwrap();
        for row in 0..probs.nrows() {
            let sum: f64 = probs.row(row).iter().sum();
            assert!((sum - 1.0).abs() < 1e-9);
        }
    }
}

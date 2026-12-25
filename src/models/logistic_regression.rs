//! Binary logistic regression trained with mini-batch gradient descent.

use anyhow::{bail, Result};
use ndarray::{Array1, Array2, ArrayView2};
use rand::rngs::StdRng;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};

use crate::models::classifier::{validate_xy, Classifier, GradientClassifier};
use crate::utils::sample_standard_normal;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogisticRegression {
    pub w: Array1<f64>,
    pub b: f64,
    pub l2: f64,
}

fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

impl LogisticRegression {
    pub fn init(n_features: usize, l2: f64, seed: u64) -> Result<Self> {
        if n_features == 0 {
            bail!("Need n_features >= 1");
        }
        let mut rng = StdRng::seed_from_u64(seed);
        let w = Array1::from_shape_fn(n_features, |_| sample_standard_normal(&mut rng) * 0.01);
        Ok(Self { w, b: 0.0, l2 })
    }

    pub fn n_features(&self) -> usize {
        self.w.len()
    }

    pub fn n_classes(&self) -> usize {
        2
    }

    pub fn decision_function(&self, x: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
        if x.ncols() != self.n_features() {
            bail!("Expected 2D input with {} features", self.n_features());
        }
        Ok(x.dot(&self.w) + self.b)
    }

    pub fn probabilities(&self, x: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
        let scores = self.decision_function(x)?;
        Ok(scores.mapv(sigmoid))
    }

    pub fn loss(&self, x: ArrayView2<'_, f64>, y: &[usize]) -> Result<f64> {
        validate_xy(self.n_features(), 2, x, y)?;
        let p = self.probabilities(x)?;
        let mut nll = 0.0;
        for (row, &label) in y.iter().enumerate() {
            let prob = if label == 1 { p[row] } else { 1.0 - p[row] };
            nll -= prob.clamp(1e-12, 1.0).ln();
        }
        nll /= y.len() as f64;
        let reg = 0.5 * self.l2 * self.w.iter().map(|v| v * v).sum::<f64>();
        Ok(nll + reg)
    }
}

impl Classifier for LogisticRegression {
    fn n_features(&self) -> usize {
        LogisticRegression::n_features(self)
    }

    fn n_classes(&self) -> usize {
        2
    }

    fn predict_proba(&self, x: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        if x.ncols() != self.n_features() {
            bail!("Expected 2D input with {} features", self.n_features());
        }
        let p = self.probabilities(x)?;
        let mut out = Array2::zeros((x.nrows(), 2));
        for row in 0..x.nrows() {
            out[[row, 0]] = 1.0 - p[row];
            out[[row, 1]] = p[row];
        }
        Ok(out)
    }

    fn loss(&self, x: ArrayView2<'_, f64>, y: &[usize]) -> Result<f64> {
        LogisticRegression::loss(self, x, y)
    }
}

impl GradientClassifier for LogisticRegression {
    fn update(&mut self, x: ArrayView2<'_, f64>, y: &[usize], lr: f64) -> Result<()> {
        validate_xy(self.n_features(), 2, x, y)?;
        let p = self.probabilities(x)?;
        let mut grad_w = Array1::<f64>::zeros(self.w.len());
        let mut grad_b = 0.0;
        let n = y.len() as f64;
        for (row, &label) in y.iter().enumerate() {
            let diff = p[row] - label as f64;
            grad_b += diff;
            for col in 0..self.w.len() {
                grad_w[col] += diff * x[[row, col]];
            }
        }
        grad_b /= n;
        for col in 0..self.w.len() {
            grad_w[col] = grad_w[col] / n + self.l2 * self.w[col];
            self.w[col] -= lr * grad_w[col];
        }
        self.b -= lr * grad_b;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn logistic_regression_learns_binary_boundary() {
        let mut rows = Vec::new();
        let mut labels = Vec::new();
        for i in 0..40 {
            let label = i % 2;
            let base = if label == 0 { -2.0 } else { 2.0 };
            rows.push(base + (i % 5) as f64 * 0.05);
            rows.push(base * 0.5 - (i % 3) as f64 * 0.05);
            labels.push(label);
        }
        let x = Array2::from_shape_vec((40, 2), rows).unwrap();
        let mut model = LogisticRegression::init(2, 0.001, 1).unwrap();
        for _ in 0..300 {
            model.update(x.view(), &labels, 0.2).unwrap();
        }
        let predictions = model.predict(x.view()).unwrap();
        assert_eq!(predictions, labels);
        let probs = model.predict_proba(x.view()).unwrap();
        for row in 0..probs.nrows() {
            assert!((probs[[row, 0]] + probs[[row, 1]] - 1.0).abs() < 1e-12);
        }
        assert!(model.loss(x.view(), &labels).unwrap() < 0.1);
        assert!(LogisticRegression::init(0, 0.0, 1).is_err());
    }
}

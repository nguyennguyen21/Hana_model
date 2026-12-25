//! Multinomial logistic regression with ndarray: the replaceable baseline model.

use anyhow::{bail, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use rand::rngs::StdRng;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};

use crate::models::classifier::{validate_xy, Classifier, GradientClassifier};
use crate::utils::sample_standard_normal;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SoftmaxRegression {
    /// Weight matrix with shape `(n_features, n_classes)`.
    pub w: Array2<f64>,
    /// Bias vector with shape `(n_classes,)`.
    pub b: Array1<f64>,
    pub l2: f64,
}

impl SoftmaxRegression {
    pub fn init(n_features: usize, n_classes: usize, l2: f64, seed: u64) -> Result<Self> {
        if n_features == 0 || n_classes < 2 {
            bail!("Need n_features >= 1 and n_classes >= 2");
        }
        let mut rng = StdRng::seed_from_u64(seed);
        let mut w = Array2::zeros((n_features, n_classes));
        for value in w.iter_mut() {
            *value = sample_standard_normal(&mut rng) * 0.01;
        }
        Ok(Self {
            w,
            b: Array1::zeros(n_classes),
            l2,
        })
    }

    pub fn n_features(&self) -> usize {
        self.w.nrows()
    }

    pub fn n_classes(&self) -> usize {
        self.w.ncols()
    }

    fn check_x(&self, x: ArrayView2<'_, f64>) -> Result<()> {
        if x.ncols() != self.n_features() {
            bail!("Expected 2D input with {} features", self.n_features());
        }
        Ok(())
    }

    fn check_xy(&self, x: ArrayView2<'_, f64>, y: &[usize]) -> Result<()> {
        self.check_x(x)?;
        if x.nrows() != y.len() || y.is_empty() {
            bail!("y must have one label per row and at least one row");
        }
        if y.iter().any(|&label| label >= self.n_classes()) {
            bail!("Labels must be in [0, {})", self.n_classes());
        }
        Ok(())
    }

    pub fn predict_proba(&self, x: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        self.check_x(x)?;
        let mut probs = x.dot(&self.w);
        let n_classes = self.n_classes();
        for mut row in probs.rows_mut() {
            let mut max_logit = f64::NEG_INFINITY;
            for col in 0..n_classes {
                let logit = row[col] + self.b[col];
                row[col] = logit;
                if logit > max_logit {
                    max_logit = logit;
                }
            }
            let mut sum = 0.0;
            for col in 0..n_classes {
                let value = (row[col] - max_logit).exp();
                row[col] = value;
                sum += value;
            }
            for col in 0..n_classes {
                row[col] /= sum;
            }
        }
        Ok(probs)
    }

    pub fn predict(&self, x: ArrayView2<'_, f64>) -> Result<Vec<usize>> {
        let probs = self.predict_proba(x)?;
        Ok(probs.rows().into_iter().map(argmax).collect())
    }

    pub fn loss(&self, x: ArrayView2<'_, f64>, y: &[usize]) -> Result<f64> {
        self.check_xy(x, y)?;
        let probs = self.predict_proba(x)?;
        let mut nll = 0.0;
        for (row, &label) in y.iter().enumerate() {
            nll -= probs[[row, label]].clamp(1e-12, 1.0).ln();
        }
        nll /= y.len() as f64;
        let reg = 0.5 * self.l2 * self.w.iter().map(|value| value * value).sum::<f64>();
        Ok(nll + reg)
    }

    pub fn gradients(
        &self,
        x: ArrayView2<'_, f64>,
        y: &[usize],
    ) -> Result<(Array2<f64>, Array1<f64>)> {
        self.check_xy(x, y)?;
        let mut probs = self.predict_proba(x)?;
        for (row, &label) in y.iter().enumerate() {
            probs[[row, label]] -= 1.0;
        }
        let n = y.len() as f64;
        let grad_w = x.t().dot(&probs) / n + self.w.mapv(|value| self.l2 * value);
        let grad_b = probs.sum_axis(Axis(0)) / n;
        Ok((grad_w, grad_b))
    }
}

pub fn argmax(row: ArrayView1<'_, f64>) -> usize {
    let mut best = 0;
    for col in 1..row.len() {
        if row[col] > row[best] {
            best = col;
        }
    }
    best
}

impl Classifier for SoftmaxRegression {
    fn n_features(&self) -> usize {
        SoftmaxRegression::n_features(self)
    }

    fn n_classes(&self) -> usize {
        SoftmaxRegression::n_classes(self)
    }

    fn predict_proba(&self, x: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        SoftmaxRegression::predict_proba(self, x)
    }

    fn loss(&self, x: ArrayView2<'_, f64>, y: &[usize]) -> Result<f64> {
        SoftmaxRegression::loss(self, x, y)
    }
}

impl GradientClassifier for SoftmaxRegression {
    fn update(&mut self, x: ArrayView2<'_, f64>, y: &[usize], lr: f64) -> Result<()> {
        validate_xy(self.n_features(), self.n_classes(), x, y)?;
        let (grad_w, grad_b) = self.gradients(x, y)?;
        for (weight, grad) in self.w.iter_mut().zip(grad_w.iter()) {
            *weight -= lr * *grad;
        }
        for (bias, grad) in self.b.iter_mut().zip(grad_b.iter()) {
            *bias -= lr * *grad;
        }
        Ok(())
    }
}

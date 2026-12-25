//! Shared classifier traits used by training, evaluation and inference engines.

use anyhow::{bail, Result};
use ndarray::{Array2, ArrayView2};
use rand::rngs::StdRng;
use rand::SeedableRng;

use crate::models::softmax_regression::argmax;

/// Common prediction interface for every classification model.
pub trait Classifier {
    fn n_features(&self) -> usize;
    fn n_classes(&self) -> usize;

    /// Row-wise class probabilities with shape `(n_rows, n_classes)`.
    fn predict_proba(&self, x: ArrayView2<'_, f64>) -> Result<Array2<f64>>;

    fn predict(&self, x: ArrayView2<'_, f64>) -> Result<Vec<usize>> {
        let probs = self.predict_proba(x)?;
        Ok(probs.rows().into_iter().map(argmax).collect())
    }

    /// Mean cross-entropy loss (lower is better). Models may override to add regularization.
    fn loss(&self, x: ArrayView2<'_, f64>, y: &[usize]) -> Result<f64> {
        validate_xy(self.n_features(), self.n_classes(), x, y)?;
        let probs = self.predict_proba(x)?;
        Ok(cross_entropy(&probs, y))
    }
}

/// Classifier trained by iterative (mini-batch) gradient updates.
pub trait GradientClassifier: Classifier + Clone {
    /// Apply one parameter update on the given batch.
    fn update(&mut self, x: ArrayView2<'_, f64>, y: &[usize], lr: f64) -> Result<()>;
}

pub fn validate_xy(
    n_features: usize,
    n_classes: usize,
    x: ArrayView2<'_, f64>,
    y: &[usize],
) -> Result<()> {
    if x.ncols() != n_features {
        bail!(
            "Expected 2D input with {n_features} features, got {}",
            x.ncols()
        );
    }
    if x.nrows() != y.len() || y.is_empty() {
        bail!("y must have one label per row and at least one row");
    }
    if y.iter().any(|&label| label >= n_classes) {
        bail!("Labels must be in [0, {n_classes})");
    }
    Ok(())
}

pub fn validate_x(n_features: usize, x: ArrayView2<'_, f64>) -> Result<()> {
    if x.ncols() != n_features {
        bail!(
            "Expected 2D input with {n_features} features, got {}",
            x.ncols()
        );
    }
    Ok(())
}

/// Row-wise mean negative log likelihood from a probability matrix.
pub fn cross_entropy(probs: &ndarray::Array2<f64>, y: &[usize]) -> f64 {
    let mut nll = 0.0;
    for (row, &label) in y.iter().enumerate() {
        nll -= probs[[row, label]].clamp(1e-12, 1.0).ln();
    }
    nll / y.len().max(1) as f64
}

/// Small random weights shared by linear models so training is seed-reproducible.
pub fn small_random_weights(shape: (usize, usize), seed: u64, scale: f64) -> ndarray::Array2<f64> {
    let mut rng = StdRng::seed_from_u64(seed);
    ndarray::Array2::from_shape_fn(shape, |_| {
        crate::utils::sample_standard_normal(&mut rng) * scale
    })
}

/// Deterministic Fisher-Yates shuffle using the crate's RNG.
pub fn shuffled_indices(n: usize, rng: &mut StdRng) -> Vec<usize> {
    use rand::seq::SliceRandom;
    let mut indices: Vec<usize> = (0..n).collect();
    indices.shuffle(rng);
    indices
}

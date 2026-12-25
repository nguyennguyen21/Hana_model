//! k-Nearest Neighbours classifier with optional inverse-distance weighting.

use anyhow::{bail, Result};
use ndarray::{Array2, ArrayView2};
use serde::{Deserialize, Serialize};

use crate::models::classifier::{validate_x, Classifier};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Knn {
    pub train_x: Array2<f64>,
    pub train_y: Vec<usize>,
    pub k: usize,
    pub n_classes: usize,
    pub distance_weighted: bool,
}

impl Knn {
    pub fn fit(
        x: ArrayView2<'_, f64>,
        y: &[usize],
        n_classes: usize,
        k: usize,
        distance_weighted: bool,
    ) -> Result<Self> {
        if n_classes < 2 {
            bail!("n_classes must be >= 2");
        }
        if x.nrows() == 0 || x.nrows() != y.len() {
            bail!("X and y must be non-empty with one label per row");
        }
        if k == 0 {
            bail!("k must be >= 1");
        }
        if k > x.nrows() {
            bail!(
                "k ({k}) cannot exceed number of training samples ({})",
                x.nrows()
            );
        }
        if x.ncols() == 0 {
            bail!("n_features must be >= 1");
        }
        if y.iter().any(|&label| label >= n_classes) {
            bail!("Labels must be in [0, {n_classes})");
        }
        Ok(Self {
            train_x: x.to_owned(),
            train_y: y.to_vec(),
            k,
            n_classes,
            distance_weighted,
        })
    }
}

impl Classifier for Knn {
    fn n_features(&self) -> usize {
        self.train_x.ncols()
    }

    fn n_classes(&self) -> usize {
        self.n_classes
    }

    fn predict_proba(&self, x: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        validate_x(self.train_x.ncols(), x)?;
        let n_train = self.train_x.nrows();
        let mut out = Array2::zeros((x.nrows(), self.n_classes));
        for row in 0..x.nrows() {
            let mut distances: Vec<(f64, usize)> = (0..n_train)
                .map(|index| {
                    let mut dist = 0.0;
                    for col in 0..self.train_x.ncols() {
                        let diff = x[[row, col]] - self.train_x[[index, col]];
                        dist += diff * diff;
                    }
                    (dist, index)
                })
                .collect();
            distances.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            let mut total_weight = 0.0;
            for &(dist, index) in distances.iter().take(self.k) {
                let weight = if self.distance_weighted {
                    1.0 / (dist.sqrt() + 1e-9)
                } else {
                    1.0
                };
                out[[row, self.train_y[index]]] += weight;
                total_weight += weight;
            }
            if total_weight > 0.0 {
                for class in 0..self.n_classes {
                    out[[row, class]] /= total_weight;
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn classifies_nearest_cluster() {
        let x = array![
            [0.0, 0.0],
            [0.1, 0.0],
            [0.0, 0.1],
            [5.0, 5.0],
            [5.1, 5.0],
            [5.0, 5.1]
        ];
        let y = vec![0, 0, 0, 1, 1, 1];
        let knn = Knn::fit(x.view(), &y, 2, 3, false).unwrap();
        let query = array![[0.05, 0.05], [4.9, 4.9]];
        assert_eq!(knn.predict(query.view()).unwrap(), vec![0, 1]);
        let probs = knn.predict_proba(query.view()).unwrap();
        assert!((probs[[0, 0]] - 1.0).abs() < 1e-12);
        assert!(Knn::fit(x.view(), &y, 2, 0, false).is_err());
        assert!(Knn::fit(x.view(), &y, 2, 7, false).is_err());

        let weighted = Knn::fit(x.view(), &y, 2, 3, true).unwrap();
        let probs = weighted.predict_proba(array![[0.0, 0.0]].view()).unwrap();
        assert!(probs[[0, 0]] > 0.99);
    }
}

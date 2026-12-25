//! Random Forest: bagged decision trees with random feature subsets per split.

use anyhow::{bail, Result};
use ndarray::{Array2, ArrayView2};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

use crate::models::classifier::{validate_x, validate_xy, Classifier};
use crate::models::decision_tree::{DecisionTree, TreeParams};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RandomForestParams {
    pub n_estimators: usize,
    pub max_depth: usize,
    pub min_samples_split: usize,
    pub min_samples_leaf: usize,
    /// Features tried at each split; `None` uses `sqrt(n_features)`.
    pub max_features: Option<usize>,
}

impl Default for RandomForestParams {
    fn default() -> Self {
        Self {
            n_estimators: 10,
            max_depth: 8,
            min_samples_split: 2,
            min_samples_leaf: 1,
            max_features: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RandomForest {
    pub trees: Vec<DecisionTree>,
    pub n_features: usize,
    pub n_classes: usize,
    pub params: RandomForestParams,
    pub seed: u64,
}

impl RandomForest {
    pub fn fit(
        x: ArrayView2<'_, f64>,
        y: &[usize],
        n_classes: usize,
        params: RandomForestParams,
        seed: u64,
    ) -> Result<Self> {
        if n_classes < 2 {
            bail!("n_classes must be >= 2");
        }
        if params.n_estimators == 0 {
            bail!("n_estimators must be >= 1");
        }
        validate_xy(x.ncols(), n_classes, x, y)?;

        let n = x.nrows();
        let mtry = params
            .max_features
            .unwrap_or_else(|| ((x.ncols() as f64).sqrt().floor() as usize).max(1))
            .clamp(1, x.ncols());

        let mut main_rng = StdRng::seed_from_u64(seed);
        let mut trees = Vec::with_capacity(params.n_estimators);
        for _ in 0..params.n_estimators {
            let mut bootstrap: Vec<usize> = Vec::with_capacity(n);
            for _ in 0..n {
                bootstrap.push(main_rng.gen_range(0..n));
            }
            let mut boot_x = Array2::zeros((n, x.ncols()));
            let mut boot_y = Vec::with_capacity(n);
            for (new_row, &old_row) in bootstrap.iter().enumerate() {
                for col in 0..x.ncols() {
                    boot_x[[new_row, col]] = x[[old_row, col]];
                }
                boot_y.push(y[old_row]);
            }
            let tree_seed: u64 = main_rng.gen();
            let tree_params = TreeParams {
                max_depth: params.max_depth,
                min_samples_split: params.min_samples_split,
                min_samples_leaf: params.min_samples_leaf,
                max_features: Some(mtry),
            };
            let tree =
                DecisionTree::fit(boot_x.view(), &boot_y, n_classes, tree_params, tree_seed)?;
            trees.push(tree);
        }

        Ok(Self {
            trees,
            n_features: x.ncols(),
            n_classes,
            params,
            seed,
        })
    }
}

impl Classifier for RandomForest {
    fn n_features(&self) -> usize {
        self.n_features
    }

    fn n_classes(&self) -> usize {
        self.n_classes
    }

    fn predict_proba(&self, x: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        validate_x(self.n_features, x)?;
        if self.trees.is_empty() {
            bail!("Random forest has no trees");
        }
        let mut out = Array2::zeros((x.nrows(), self.n_classes));
        for tree in &self.trees {
            let probs = tree.predict_proba(x)?;
            out += &probs;
        }
        let n = self.trees.len() as f64;
        Ok(out.mapv(|value| value / n))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::decision_tree::TreeParams;

    #[test]
    fn forest_separates_two_clusters() {
        let mut rows = Vec::new();
        let mut labels = Vec::new();
        for i in 0..60 {
            let shift = if i % 2 == 0 { -3.0 } else { 3.0 };
            rows.push(shift + (i % 7) as f64 * 0.05);
            rows.push(-shift + (i % 5) as f64 * 0.05);
            labels.push(i % 2);
        }
        let x = Array2::from_shape_vec((60, 2), rows).unwrap();
        let forest = RandomForest::fit(
            x.view(),
            &labels,
            2,
            RandomForestParams {
                n_estimators: 7,
                max_depth: 5,
                ..RandomForestParams::default()
            },
            42,
        )
        .unwrap();
        assert_eq!(forest.trees.len(), 7);
        let predictions = forest.predict(x.view()).unwrap();
        let accuracy = predictions
            .iter()
            .zip(&labels)
            .filter(|(p, y)| p == y)
            .count() as f64
            / labels.len() as f64;
        assert!(accuracy > 0.95, "accuracy {accuracy}");
        let probs = forest.predict_proba(x.view()).unwrap();
        for row in 0..probs.nrows() {
            let sum: f64 = probs.row(row).iter().sum();
            assert!((sum - 1.0).abs() < 1e-9);
        }
        // A single tree model still exposes the same tree construction API.
        assert!(DecisionTree::fit(x.view(), &labels, 2, TreeParams::default(), 1).is_ok());
    }
}

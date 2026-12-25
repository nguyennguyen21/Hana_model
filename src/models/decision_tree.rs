//! CART decision tree classifier with Gini impurity, used standalone and by Random Forest.

use anyhow::{bail, Result};
use ndarray::{Array2, ArrayView2};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};

use crate::models::classifier::{validate_x, validate_xy, Classifier};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum TreeNode {
    Leaf {
        probs: Vec<f64>,
        n: usize,
    },
    Split {
        feature: usize,
        threshold: f64,
        left: Box<TreeNode>,
        right: Box<TreeNode>,
        probs: Vec<f64>,
        n: usize,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TreeParams {
    pub max_depth: usize,
    pub min_samples_split: usize,
    pub min_samples_leaf: usize,
    /// Number of features considered at each split (`None` = all features).
    pub max_features: Option<usize>,
}

impl Default for TreeParams {
    fn default() -> Self {
        Self {
            max_depth: 8,
            min_samples_split: 2,
            min_samples_leaf: 1,
            max_features: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionTree {
    pub root: Option<TreeNode>,
    pub n_features: usize,
    pub n_classes: usize,
    pub params: TreeParams,
    pub seed: u64,
}

fn gini_from_counts(counts: &[usize], total: usize) -> f64 {
    if total == 0 {
        return 0.0;
    }
    let mut sum_sq = 0.0;
    for &count in counts {
        let p = count as f64 / total as f64;
        sum_sq += p * p;
    }
    1.0 - sum_sq
}

struct Builder<'x, 'y> {
    x: ArrayView2<'x, f64>,
    y: &'y [usize],
    n_classes: usize,
    params: TreeParams,
    rng: StdRng,
}

impl<'x, 'y> Builder<'x, 'y> {
    fn probs(counts: &[usize], n: usize) -> Vec<f64> {
        counts
            .iter()
            .map(|&count| count as f64 / n.max(1) as f64)
            .collect()
    }

    fn build(&mut self, indices: &[usize], depth: usize) -> TreeNode {
        let n = indices.len();
        let mut counts = vec![0usize; self.n_classes];
        for &index in indices {
            counts[self.y[index]] += 1;
        }
        let probs = Self::probs(&counts, n);
        let pure = counts.iter().any(|&count| count == n);

        let leaf = TreeNode::Leaf {
            probs: probs.clone(),
            n,
        };
        if depth >= self.params.max_depth
            || n < self.params.min_samples_split
            || n < self.params.min_samples_leaf.saturating_mul(2)
            || pure
        {
            return leaf;
        }

        let all_features = self.x.ncols();
        let mut features: Vec<usize> = if let Some(m) = self.params.max_features {
            let m = m.clamp(1, all_features);
            let mut all: Vec<usize> = (0..all_features).collect();
            all.shuffle(&mut self.rng);
            all.into_iter().take(m).collect()
        } else {
            (0..all_features).collect()
        };
        features.sort_unstable();

        let parent_impurity = gini_from_counts(&counts, n);
        let mut best: Option<(usize, f64, f64, Vec<usize>, Vec<usize>)> = None;

        for feature in features {
            let mut values: Vec<(f64, usize)> = indices
                .iter()
                .map(|&index| (self.x[[index, feature]], self.y[index]))
                .collect();
            values.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

            let mut left_counts = vec![0usize; self.n_classes];
            let mut right_counts = counts.clone();
            for i in 0..values.len().saturating_sub(1) {
                let (value, label) = values[i];
                left_counts[label] += 1;
                right_counts[label] -= 1;
                let next_value = values[i + 1].0;
                if next_value - value <= 1e-15 {
                    continue;
                }
                let left_n = i + 1;
                let right_n = n - left_n;
                if left_n < self.params.min_samples_leaf || right_n < self.params.min_samples_leaf {
                    continue;
                }
                let weighted = (left_n as f64 / n as f64) * gini_from_counts(&left_counts, left_n)
                    + (right_n as f64 / n as f64) * gini_from_counts(&right_counts, right_n);
                let threshold = value + (next_value - value) * 0.5;
                if threshold > value && threshold <= next_value {
                    let improves = best
                        .as_ref()
                        .map(|(_, _, best_gini, _, _)| weighted < *best_gini - 1e-12)
                        .unwrap_or(weighted < parent_impurity - 1e-12);
                    if improves {
                        let left: Vec<usize> = indices
                            .iter()
                            .copied()
                            .filter(|&index| self.x[[index, feature]] <= threshold)
                            .collect();
                        let right: Vec<usize> = indices
                            .iter()
                            .copied()
                            .filter(|&index| !(self.x[[index, feature]] <= threshold))
                            .collect();
                        if !left.is_empty() && !right.is_empty() {
                            best = Some((feature, threshold, weighted, left, right));
                        }
                    }
                }
            }
        }

        match best {
            Some((feature, threshold, _, left, right)) => {
                let left_node = self.build(&left, depth + 1);
                let right_node = self.build(&right, depth + 1);
                TreeNode::Split {
                    feature,
                    threshold,
                    left: Box::new(left_node),
                    right: Box::new(right_node),
                    probs,
                    n,
                }
            }
            None => leaf,
        }
    }
}

fn leaf_probs<'a>(node: &'a TreeNode, x: &[f64]) -> &'a [f64] {
    match node {
        TreeNode::Leaf { probs, .. } => probs,
        TreeNode::Split {
            feature,
            threshold,
            left,
            right,
            ..
        } => {
            if x[*feature] <= *threshold {
                leaf_probs(left, x)
            } else {
                leaf_probs(right, x)
            }
        }
    }
}

impl DecisionTree {
    pub fn fit(
        x: ArrayView2<'_, f64>,
        y: &[usize],
        n_classes: usize,
        params: TreeParams,
        seed: u64,
    ) -> Result<Self> {
        if n_classes < 2 {
            bail!("n_classes must be >= 2");
        }
        validate_xy(x.ncols(), n_classes, x, y)?;
        if params.max_depth == 0 {
            bail!("max_depth must be >= 1");
        }
        if params.min_samples_split == 0 || params.min_samples_leaf == 0 {
            bail!("min_samples_split and min_samples_leaf must be >= 1");
        }
        let rng = StdRng::seed_from_u64(seed);
        let mut builder = Builder {
            x,
            y,
            n_classes,
            params: params.clone(),
            rng,
        };
        let indices: Vec<usize> = (0..x.nrows()).collect();
        let root = builder.build(&indices, 0);
        Ok(Self {
            root: Some(root),
            n_features: x.ncols(),
            n_classes,
            params,
            seed,
        })
    }

    pub fn node_count(&self) -> usize {
        fn count(node: &TreeNode) -> usize {
            match node {
                TreeNode::Leaf { .. } => 1,
                TreeNode::Split { left, right, .. } => 1 + count(left) + count(right),
            }
        }
        self.root.as_ref().map(count).unwrap_or(0)
    }

    pub fn depth(&self) -> usize {
        fn depth(node: &TreeNode) -> usize {
            match node {
                TreeNode::Leaf { .. } => 1,
                TreeNode::Split { left, right, .. } => 1 + depth(left).max(depth(right)),
            }
        }
        self.root.as_ref().map(depth).unwrap_or(0)
    }
}

impl Classifier for DecisionTree {
    fn n_features(&self) -> usize {
        self.n_features
    }

    fn n_classes(&self) -> usize {
        self.n_classes
    }

    fn predict_proba(&self, x: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        validate_x(self.n_features, x)?;
        let root = self
            .root
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Decision tree is not fitted"))?;
        let mut out = Array2::zeros((x.nrows(), self.n_classes));
        for row in 0..x.nrows() {
            let values = x.row(row).to_vec();
            let probs = leaf_probs(root, &values);
            for class in 0..self.n_classes {
                out[[row, class]] = probs[class];
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tree_fits_nonlinear_boundary_and_is_deterministic() {
        // Class 1 in a central cluster, class 0 in two clusters either side of it.
        // A single stump can only reach 75%, while a depth-2 tree separates both sides.
        let mut rows = Vec::new();
        let mut labels = Vec::new();
        for i in 0..40 {
            let (a, b, label) = if i < 20 {
                (
                    (i % 5) as f64 * 0.05 - 0.1,
                    (i % 4) as f64 * 0.05 - 0.075,
                    1,
                )
            } else if i < 30 {
                (-5.0 + (i % 5) as f64 * 0.05, (i % 3) as f64 * 0.05, 0)
            } else {
                (5.0 + (i % 5) as f64 * 0.05, (i % 3) as f64 * 0.05, 0)
            };
            rows.push(a);
            rows.push(b);
            labels.push(label);
        }
        let x = Array2::from_shape_vec((40, 2), rows).unwrap();
        let params = TreeParams {
            max_depth: 3,
            ..TreeParams::default()
        };
        let tree = DecisionTree::fit(x.view(), &labels, 2, params.clone(), 1).unwrap();
        let acc = tree
            .predict(x.view())
            .unwrap()
            .iter()
            .zip(&labels)
            .filter(|(p, y)| p == y)
            .count();
        assert_eq!(acc, 40);
        assert!(tree.depth() >= 2);

        let stump = DecisionTree::fit(
            x.view(),
            &labels,
            2,
            TreeParams {
                max_depth: 1,
                ..params
            },
            1,
        )
        .unwrap();
        let acc_stump = stump
            .predict(x.view())
            .unwrap()
            .iter()
            .zip(&labels)
            .filter(|(p, y)| p == y)
            .count();
        assert!(acc_stump <= 30, "stump accuracy {acc_stump}/40");
    }
}

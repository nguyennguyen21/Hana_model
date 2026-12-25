//! Unified model enum so checkpoints, training and evaluation can handle every model type.

use std::fmt;
use std::str::FromStr;

use anyhow::{bail, Result};
use ndarray::ArrayView2;
use serde::{Deserialize, Serialize};

use crate::models::classifier::Classifier;
use crate::models::decision_tree::DecisionTree;
use crate::models::knn::Knn;
use crate::models::logistic_regression::LogisticRegression;
use crate::models::neural_network::NeuralNetwork;
use crate::models::random_forest::RandomForest;
use crate::models::softmax_regression::SoftmaxRegression;
use crate::models::svm::Svm;

/// Model families supported by the training and serving engines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ModelKind {
    #[default]
    SoftmaxRegression,
    LogisticRegression,
    DecisionTree,
    RandomForest,
    Knn,
    Svm,
    NeuralNetwork,
}

impl ModelKind {
    pub const ALL: [ModelKind; 7] = [
        ModelKind::SoftmaxRegression,
        ModelKind::LogisticRegression,
        ModelKind::DecisionTree,
        ModelKind::RandomForest,
        ModelKind::Knn,
        ModelKind::Svm,
        ModelKind::NeuralNetwork,
    ];

    pub fn as_str(&self) -> &'static str {
        match self {
            ModelKind::SoftmaxRegression => "softmax_regression",
            ModelKind::LogisticRegression => "logistic_regression",
            ModelKind::DecisionTree => "decision_tree",
            ModelKind::RandomForest => "random_forest",
            ModelKind::Knn => "knn",
            ModelKind::Svm => "svm",
            ModelKind::NeuralNetwork => "neural_network",
        }
    }
}

impl fmt::Display for ModelKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ModelKind {
    type Err = anyhow::Error;

    fn from_str(text: &str) -> Result<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "softmax_regression" | "softmax" => Ok(ModelKind::SoftmaxRegression),
            "logistic_regression" | "logistic" => Ok(ModelKind::LogisticRegression),
            "decision_tree" | "tree" => Ok(ModelKind::DecisionTree),
            "random_forest" | "forest" | "rf" => Ok(ModelKind::RandomForest),
            "knn" | "k_nearest_neighbors" => Ok(ModelKind::Knn),
            "svm" | "linear_svm" => Ok(ModelKind::Svm),
            "neural_network" | "mlp" | "nn" => Ok(ModelKind::NeuralNetwork),
            other => bail!(
                "Unknown model kind '{}' (expected one of: {})",
                other,
                ModelKind::ALL
                    .iter()
                    .map(|kind| kind.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        }
    }
}

/// Every trained classification model, tagged by `model_type` in JSON checkpoints.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "model_type", rename_all = "snake_case")]
pub enum Model {
    SoftmaxRegression(SoftmaxRegression),
    LogisticRegression(LogisticRegression),
    DecisionTree(DecisionTree),
    RandomForest(RandomForest),
    Knn(Knn),
    Svm(Svm),
    NeuralNetwork(NeuralNetwork),
}

impl From<SoftmaxRegression> for Model {
    fn from(model: SoftmaxRegression) -> Self {
        Model::SoftmaxRegression(model)
    }
}

impl Model {
    pub fn kind(&self) -> ModelKind {
        match self {
            Model::SoftmaxRegression(_) => ModelKind::SoftmaxRegression,
            Model::LogisticRegression(_) => ModelKind::LogisticRegression,
            Model::DecisionTree(_) => ModelKind::DecisionTree,
            Model::RandomForest(_) => ModelKind::RandomForest,
            Model::Knn(_) => ModelKind::Knn,
            Model::Svm(_) => ModelKind::Svm,
            Model::NeuralNetwork(_) => ModelKind::NeuralNetwork,
        }
    }

    pub fn kind_name(&self) -> &'static str {
        self.kind().as_str()
    }

    pub fn n_features(&self) -> usize {
        match self {
            Model::SoftmaxRegression(m) => m.n_features(),
            Model::LogisticRegression(m) => m.n_features(),
            Model::DecisionTree(m) => m.n_features(),
            Model::RandomForest(m) => m.n_features(),
            Model::Knn(m) => m.n_features(),
            Model::Svm(m) => m.n_features(),
            Model::NeuralNetwork(m) => m.n_features(),
        }
    }

    pub fn n_classes(&self) -> usize {
        match self {
            Model::SoftmaxRegression(m) => m.n_classes(),
            Model::LogisticRegression(m) => m.n_classes(),
            Model::DecisionTree(m) => m.n_classes(),
            Model::RandomForest(m) => m.n_classes(),
            Model::Knn(m) => m.n_classes(),
            Model::Svm(m) => m.n_classes(),
            Model::NeuralNetwork(m) => m.n_classes(),
        }
    }

    pub fn as_softmax(&self) -> Option<&SoftmaxRegression> {
        match self {
            Model::SoftmaxRegression(model) => Some(model),
            _ => None,
        }
    }

    /// Validate that stored parameters are finite and consistent.
    pub fn validate(&self) -> Result<()> {
        match self {
            Model::SoftmaxRegression(m) => {
                if m.n_features() == 0 || m.n_classes() < 2 {
                    bail!("Checkpoint has invalid model shape");
                }
                if m.b.len() != m.n_classes() {
                    bail!("Checkpoint bias length does not match n_classes");
                }
                if !m.l2.is_finite() || m.l2 < 0.0 {
                    bail!("Checkpoint has invalid l2");
                }
                if m.w.iter().any(|v| !v.is_finite()) || m.b.iter().any(|v| !v.is_finite()) {
                    bail!("Checkpoint has non-finite weights");
                }
            }
            Model::LogisticRegression(m) => {
                if m.n_features() == 0 {
                    bail!("Checkpoint has invalid model shape");
                }
                if !m.l2.is_finite() || m.l2 < 0.0 {
                    bail!("Checkpoint has invalid l2");
                }
                if !m.b.is_finite() || m.w.iter().any(|v| !v.is_finite()) {
                    bail!("Checkpoint has non-finite weights");
                }
            }
            Model::DecisionTree(m) => {
                if m.n_features == 0 || m.n_classes < 2 {
                    bail!("Checkpoint has invalid tree shape");
                }
                if m.root.is_none() {
                    bail!("Checkpoint decision tree is empty");
                }
            }
            Model::RandomForest(m) => {
                if m.n_features == 0 || m.n_classes < 2 || m.trees.is_empty() {
                    bail!("Checkpoint random forest is empty");
                }
            }
            Model::Knn(m) => {
                if m.n_features() == 0 || m.n_classes < 2 || m.k == 0 || m.k > m.train_x.nrows() {
                    bail!("Checkpoint KNN parameters are invalid");
                }
                if m.train_x.nrows() != m.train_y.len() {
                    bail!("Checkpoint KNN train data is inconsistent");
                }
                if m.train_x.iter().any(|v| !v.is_finite()) {
                    bail!("Checkpoint has non-finite KNN training data");
                }
            }
            Model::Svm(m) => {
                if m.n_features == 0 || m.n_classes < 2 {
                    bail!("Checkpoint has invalid SVM shape");
                }
                if m.weights.dim() != (m.n_classes, m.n_features) || m.biases.len() != m.n_classes {
                    bail!("Checkpoint SVM parameter shape mismatch");
                }
                if !m.l2.is_finite() || m.l2 < 0.0 {
                    bail!("Checkpoint has invalid l2");
                }
                if m.weights.iter().any(|v| !v.is_finite())
                    || m.biases.iter().any(|v| !v.is_finite())
                {
                    bail!("Checkpoint has non-finite weights");
                }
            }
            Model::NeuralNetwork(m) => {
                if m.n_features == 0 || m.n_classes < 2 || m.layers.is_empty() {
                    bail!("Checkpoint has invalid neural network shape");
                }
                let mut width = m.n_features;
                for layer in &m.layers {
                    if layer.weights.nrows() != width || layer.weights.ncols() == 0 {
                        bail!("Checkpoint neural network layer shape mismatch");
                    }
                    if layer.bias.len() != layer.weights.ncols() {
                        bail!("Checkpoint neural network bias shape mismatch");
                    }
                    if layer.weights.iter().any(|v| !v.is_finite())
                        || layer.bias.iter().any(|v| !v.is_finite())
                    {
                        bail!("Checkpoint has non-finite weights");
                    }
                    width = layer.weights.ncols();
                }
                if width != m.n_classes {
                    bail!("Checkpoint neural network output width mismatch");
                }
                if !m.l2.is_finite() || m.l2 < 0.0 {
                    bail!("Checkpoint has invalid l2");
                }
            }
        }
        Ok(())
    }
}

impl Classifier for Model {
    fn n_features(&self) -> usize {
        Model::n_features(self)
    }

    fn n_classes(&self) -> usize {
        Model::n_classes(self)
    }

    fn predict_proba(&self, x: ArrayView2<'_, f64>) -> Result<ndarray::Array2<f64>> {
        match self {
            Model::SoftmaxRegression(m) => Classifier::predict_proba(m, x),
            Model::LogisticRegression(m) => Classifier::predict_proba(m, x),
            Model::DecisionTree(m) => Classifier::predict_proba(m, x),
            Model::RandomForest(m) => Classifier::predict_proba(m, x),
            Model::Knn(m) => Classifier::predict_proba(m, x),
            Model::Svm(m) => Classifier::predict_proba(m, x),
            Model::NeuralNetwork(m) => Classifier::predict_proba(m, x),
        }
    }

    fn loss(&self, x: ArrayView2<'_, f64>, y: &[usize]) -> Result<f64> {
        match self {
            Model::SoftmaxRegression(m) => Classifier::loss(m, x, y),
            Model::LogisticRegression(m) => Classifier::loss(m, x, y),
            Model::DecisionTree(m) => Classifier::loss(m, x, y),
            Model::RandomForest(m) => Classifier::loss(m, x, y),
            Model::Knn(m) => Classifier::loss(m, x, y),
            Model::Svm(m) => Classifier::loss(m, x, y),
            Model::NeuralNetwork(m) => Classifier::loss(m, x, y),
        }
    }
}

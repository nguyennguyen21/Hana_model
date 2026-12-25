//! Training engine: mini-batch gradient training for iterative models, one-shot fits for
//! tree/forest/KNN models, early stopping, LR scheduling and best-checkpoint selection.

use std::path::{Path, PathBuf};

use anyhow::{bail, Result};
use rand::rngs::StdRng;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};

use crate::config::{resolve_path, Config};
use crate::data::dataset::{load_scaler, load_split, DatasetSplit};
use crate::data::versioning::load_manifest;
use crate::models::checkpoint::{Checkpoint, CheckpointMetadata};
use crate::models::classifier::{shuffled_indices, Classifier, GradientClassifier};
use crate::models::decision_tree::{DecisionTree, TreeParams};
use crate::models::knn::Knn;
use crate::models::logistic_regression::LogisticRegression;
use crate::models::model::{Model, ModelKind};
use crate::models::neural_network::NeuralNetwork;
use crate::models::random_forest::{RandomForest, RandomForestParams};
use crate::models::softmax_regression::SoftmaxRegression;
use crate::models::svm::Svm;
use crate::training::early_stopping::EarlyStopping;
use crate::training::scheduler::LrSchedule;
use crate::utils::io::write_json;
use crate::utils::round6;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpochMetrics {
    pub epoch: usize,
    pub train_loss: f64,
    pub val_loss: f64,
    pub val_accuracy: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct TrainReport {
    #[serde(flatten)]
    pub metadata: CheckpointMetadata,
    pub model_type: String,
    pub epochs_run: usize,
    pub early_stopped: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset_version: Option<String>,
    pub history: Vec<EpochMetrics>,
}

#[derive(Debug)]
pub struct TrainOutput {
    pub report: TrainReport,
    pub checkpoint_path: PathBuf,
}

/// Result of fitting one model on one train/validation pair (used by `train`, `tune`, CV).
#[derive(Debug, Clone)]
pub struct TrainedModel {
    pub model: Model,
    pub metadata: CheckpointMetadata,
    pub history: Vec<EpochMetrics>,
    pub epochs_run: usize,
    pub early_stopped: bool,
}

pub fn accuracy(predictions: &[usize], y: &[usize]) -> f64 {
    if y.is_empty() {
        return 0.0;
    }
    let correct = predictions
        .iter()
        .zip(y)
        .filter(|(pred, target)| pred == target)
        .count();
    correct as f64 / y.len() as f64
}

struct GradientFit<M> {
    model: M,
    history: Vec<EpochMetrics>,
    best_epoch: usize,
    best_val_loss: f64,
    best_val_accuracy: f64,
    epochs_run: usize,
    early_stopped: bool,
}

fn fit_gradient<M: GradientClassifier>(
    mut model: M,
    cfg: &Config,
    train: &DatasetSplit,
    val: &DatasetSplit,
) -> Result<GradientFit<M>> {
    let schedule = cfg
        .training
        .lr_schedule
        .clone()
        .unwrap_or_else(LrSchedule::default);
    let epochs = cfg.training.epochs;
    let batch_size = cfg.training.batch_size;
    let mut rng = StdRng::seed_from_u64(cfg.seed);

    let mut best_val_loss = f64::INFINITY;
    let mut best_epoch = 0usize;
    let mut best_val_accuracy = 0.0f64;
    let mut best_model = model.clone();
    let mut history = Vec::with_capacity(epochs);
    let mut epochs_run = 0usize;
    let mut early = cfg.training.early_stopping.as_ref().map(EarlyStopping::new);
    let mut early_stopped = false;

    for epoch in 1..=epochs {
        let lr = schedule.learning_rate(epoch - 1, cfg.training.learning_rate);
        let order = shuffled_indices(train.len(), &mut rng);
        for batch_indices in order.chunks(batch_size) {
            let batch = train.subset(batch_indices);
            model.update(batch.x.view(), &batch.y, lr)?;
        }

        let train_loss = model.loss(train.x.view(), &train.y)?;
        let val_loss = model.loss(val.x.view(), &val.y)?;
        let val_predictions = model.predict(val.x.view())?;
        let val_accuracy = accuracy(&val_predictions, &val.y);
        history.push(EpochMetrics {
            epoch,
            train_loss: round6(train_loss),
            val_loss: round6(val_loss),
            val_accuracy: round6(val_accuracy),
        });
        epochs_run = epoch;

        if val_loss < best_val_loss {
            best_val_loss = val_loss;
            best_epoch = epoch;
            best_val_accuracy = val_accuracy;
            best_model = model.clone();
        }
        if let Some(early) = early.as_mut() {
            if early.update(epoch, val_loss) {
                early_stopped = true;
                break;
            }
        }
    }

    Ok(GradientFit {
        model: best_model,
        history,
        best_epoch,
        best_val_loss,
        best_val_accuracy,
        epochs_run,
        early_stopped,
    })
}

fn one_shot_fit(
    model: Model,
    cfg: &Config,
    train: &DatasetSplit,
    val: &DatasetSplit,
) -> Result<TrainedModel> {
    let train_loss = model.loss(train.x.view(), &train.y)?;
    let val_loss = model.loss(val.x.view(), &val.y)?;
    let val_accuracy = accuracy(&model.predict(val.x.view())?, &val.y);
    let history = vec![EpochMetrics {
        epoch: 1,
        train_loss: round6(train_loss),
        val_loss: round6(val_loss),
        val_accuracy: round6(val_accuracy),
    }];
    let metadata = CheckpointMetadata {
        n_features: model.n_features(),
        n_classes: model.n_classes(),
        l2: cfg.model.l2,
        seed: cfg.seed,
        best_epoch: 1,
        val_loss: round6(val_loss),
        val_accuracy: round6(val_accuracy),
    };
    Ok(TrainedModel {
        model,
        metadata,
        history,
        epochs_run: 1,
        early_stopped: false,
    })
}

fn finish_gradient<M: GradientClassifier>(
    fit: GradientFit<M>,
    model: Model,
    cfg: &Config,
) -> TrainedModel {
    let metadata = CheckpointMetadata {
        n_features: fit.model.n_features(),
        n_classes: fit.model.n_classes(),
        l2: cfg.model.l2,
        seed: cfg.seed,
        best_epoch: fit.best_epoch,
        val_loss: round6(fit.best_val_loss),
        val_accuracy: round6(fit.best_val_accuracy),
    };
    let _ = model;
    TrainedModel {
        model,
        metadata,
        history: fit.history,
        epochs_run: fit.epochs_run,
        early_stopped: fit.early_stopped,
    }
}

/// Build and fit the configured model family on already-scaled splits.
pub fn train_on_split(
    cfg: &Config,
    train: &DatasetSplit,
    val: &DatasetSplit,
) -> Result<TrainedModel> {
    if train.x.ncols() != cfg.data.n_features {
        bail!(
            "Processed train has {} features, config expects {}",
            train.x.ncols(),
            cfg.data.n_features
        );
    }
    if val.x.ncols() != train.x.ncols() {
        bail!("Processed val has a different feature count than train");
    }
    let n_features = train.x.ncols();
    let n_classes = cfg.data.n_classes;
    let l2 = cfg.model.l2;

    match cfg.model.kind {
        ModelKind::SoftmaxRegression => {
            let init = SoftmaxRegression::init(n_features, n_classes, l2, cfg.seed)?;
            let fit = fit_gradient(init, cfg, train, val)?;
            let model = Model::SoftmaxRegression(fit.model.clone());
            Ok(finish_gradient(fit, model, cfg))
        }
        ModelKind::LogisticRegression => {
            if n_classes != 2 {
                bail!(
                    "logistic_regression supports binary classification (n_classes = 2); got {n_classes}. Use softmax_regression for multiclass."
                );
            }
            let init = LogisticRegression::init(n_features, l2, cfg.seed)?;
            let fit = fit_gradient(init, cfg, train, val)?;
            let model = Model::LogisticRegression(fit.model.clone());
            Ok(finish_gradient(fit, model, cfg))
        }
        ModelKind::Svm => {
            let init = Svm::init(n_features, n_classes, l2, cfg.seed)?;
            let fit = fit_gradient(init, cfg, train, val)?;
            let model = Model::Svm(fit.model.clone());
            Ok(finish_gradient(fit, model, cfg))
        }
        ModelKind::NeuralNetwork => {
            let init = NeuralNetwork::init(
                n_features,
                &cfg.model.hidden_layers,
                n_classes,
                cfg.model.activation,
                l2,
                cfg.seed,
            )?;
            let fit = fit_gradient(init, cfg, train, val)?;
            let model = Model::NeuralNetwork(fit.model.clone());
            Ok(finish_gradient(fit, model, cfg))
        }
        ModelKind::DecisionTree => {
            let params = TreeParams {
                max_depth: cfg.model.max_depth,
                min_samples_split: cfg.model.min_samples_split,
                min_samples_leaf: cfg.model.min_samples_leaf,
                max_features: cfg.model.max_features,
            };
            let tree = DecisionTree::fit(train.x.view(), &train.y, n_classes, params, cfg.seed)?;
            one_shot_fit(Model::DecisionTree(tree), cfg, train, val)
        }
        ModelKind::RandomForest => {
            let params = RandomForestParams {
                n_estimators: cfg.model.n_estimators,
                max_depth: cfg.model.max_depth,
                min_samples_split: cfg.model.min_samples_split,
                min_samples_leaf: cfg.model.min_samples_leaf,
                max_features: cfg.model.max_features,
            };
            let forest = RandomForest::fit(train.x.view(), &train.y, n_classes, params, cfg.seed)?;
            one_shot_fit(Model::RandomForest(forest), cfg, train, val)
        }
        ModelKind::Knn => {
            let knn = Knn::fit(
                train.x.view(),
                &train.y,
                n_classes,
                cfg.model.k,
                cfg.model.distance_weighted,
            )?;
            one_shot_fit(Model::Knn(knn), cfg, train, val)
        }
    }
}

pub fn train_model(cfg: &Config, root: &Path) -> Result<TrainOutput> {
    let processed_dir = resolve_path(root, &cfg.data.processed_dir);
    let train = load_split(&processed_dir.join("train.json"))?;
    let val = load_split(&processed_dir.join("val.json"))?;
    let scaler = load_scaler(&processed_dir)?;

    if scaler.mean.len() != train.x.ncols() {
        bail!("Scaler feature count does not match train");
    }
    let dataset_version = load_manifest(&processed_dir)?.map(|manifest| manifest.version);

    let trained = train_on_split(cfg, &train, &val)?;
    let checkpoint = Checkpoint::new(
        trained.model.clone(),
        scaler.mean,
        scaler.std,
        trained.metadata.clone(),
    )?;
    let checkpoint_path = resolve_path(root, &cfg.output.checkpoint);
    checkpoint.save(&checkpoint_path)?;

    let report = TrainReport {
        metadata: trained.metadata,
        model_type: trained.model.kind_name().to_string(),
        epochs_run: trained.epochs_run,
        early_stopped: trained.early_stopped,
        dataset_version,
        history: trained.history,
    };
    write_json(&resolve_path(root, &cfg.output.train_metrics), &report)?;
    Ok(TrainOutput {
        report,
        checkpoint_path,
    })
}

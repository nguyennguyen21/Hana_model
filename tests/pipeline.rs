//! Core checks for config, data validation, leakage-free preprocessing, training and inference.
//!
//! Run from the project root: `cargo test --workspace`

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use hana::config::{resolve_config, resolve_path};
use hana::data::dataset::{load_scaler, load_split, StandardScaler};
use hana::data::make_dataset::{generate_blobs, write_raw_csv};
use hana::data::preprocess::{load_raw_csv, prepare_data, split_dataset};
use hana::evaluation::evaluate::evaluate_model;
use hana::inference::predict::{predict, predict_from_csv, read_features_csv};
use hana::models::checkpoint::{Checkpoint, CheckpointMetadata};
use hana::models::softmax_regression::SoftmaxRegression;
use hana::training::train::train_model;
use ndarray::{s, Array2};
use serde_json::json;
use tempfile::tempdir;

fn write_test_config(root: &Path) -> PathBuf {
    let config = json!({
        "seed": 7,
        "data": {
            "n_samples": 1200,
            "n_features": 4,
            "n_classes": 3,
            "val_size": 0.2,
            "test_size": 0.2,
            "raw_path": "data/raw/tabular/none/general/dataset.csv",
            "processed_dir": "data/processed"
        },
        "model": {"l2": 0.001},
        "training": {"epochs": 60, "learning_rate": 0.2, "batch_size": 32},
        "output": {
            "checkpoint": "models/checkpoints/best.json",
            "train_metrics": "reports/metrics/train_metrics.json"
        }
    });
    let path = root.join("configs").join("train.json");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, serde_json::to_string_pretty(&config).unwrap()).unwrap();
    path
}

#[test]
fn raw_csv_roundtrip_and_validation() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let raw_path = root.join("data.csv");
    let (x, y) = generate_blobs(120, 3, 3, 1).unwrap();
    write_raw_csv(&raw_path, &x, &y).unwrap();

    let (loaded_x, loaded_y) = load_raw_csv(&raw_path, 3, 3).unwrap();
    assert_eq!(loaded_y, y);
    assert_eq!(loaded_x.dim(), x.dim());
    for (loaded, original) in loaded_x.iter().zip(x.iter()) {
        assert!((loaded - original).abs() < 1e-5);
    }

    let cases = [
        ("missing column", "f0,f1,target\n1.0,2.0,0\n"),
        ("not numeric", "f0,f1,f2,target\n1.0,oops,2.0,0\n"),
        ("nan feature", "f0,f1,f2,target\n1.0,nan,2.0,0\n"),
        ("target out of range", "f0,f1,f2,target\n1.0,2.0,3.0,3\n"),
        ("float target", "f0,f1,f2,target\n1.0,2.0,3.0,1.5\n"),
        ("empty", "f0,f1,f2,target\n"),
    ];
    let bad_path = root.join("bad.csv");
    for (name, content) in cases {
        fs::write(&bad_path, content).unwrap();
        assert!(
            load_raw_csv(&bad_path, 3, 3).is_err(),
            "case should fail: {name}"
        );
    }
    assert!(load_raw_csv(&root.join("missing.csv"), 3, 3).is_err());
}

#[test]
fn split_is_stratified_and_complete() {
    let n_per_class = 10usize;
    let total = n_per_class * 3;
    let x = Array2::from_shape_fn(
        (total, 2),
        |(row, col)| {
            if col == 0 {
                row as f64
            } else {
                2.0
            }
        },
    );
    let y: Vec<usize> = (0..3usize)
        .flat_map(|class| std::iter::repeat(class).take(n_per_class))
        .collect();

    let (train, val, test) = split_dataset(x.view(), &y, 0.2, 0.2, 3).unwrap();
    assert_eq!((train.len(), val.len(), test.len()), (18, 6, 6));
    for split in [&train, &val, &test] {
        let classes: BTreeSet<usize> = split.y.iter().copied().collect();
        assert_eq!(classes.len(), 3);
    }

    let mut all_ids: Vec<usize> = train
        .x
        .column(0)
        .iter()
        .chain(val.x.column(0).iter())
        .chain(test.x.column(0).iter())
        .map(|value| *value as usize)
        .collect();
    all_ids.sort_unstable();
    assert_eq!(all_ids, (0..total).collect::<Vec<_>>());

    let scaler = StandardScaler::fit(train.x.view()).unwrap();
    for col in 0..2 {
        let expected_mean = train.x.column(col).iter().sum::<f64>() / train.len() as f64;
        assert!((scaler.mean[col] - expected_mean).abs() < 1e-12);
    }
    assert_eq!(scaler.std[1], 1.0); // zero-variance column must not divide by zero
    let scaled = scaler.transform(train.x.view()).unwrap();
    for col in 0..2 {
        let mean = scaled.column(col).iter().sum::<f64>() / scaled.nrows() as f64;
        assert!(mean.abs() < 1e-12);
    }

    assert!(StandardScaler::fit(Array2::<f64>::zeros((0, 2)).view()).is_err());
    let single_class = [0usize, 0];
    let two_rows = Array2::from_shape_vec((2, 1), vec![0.0, 1.0]).unwrap();
    assert!(split_dataset(two_rows.view(), &single_class, 0.2, 0.2, 0).is_err());
}

#[test]
fn end_to_end_from_raw_csv_to_evaluation() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let config_path = write_test_config(root);
    let (cfg, config_root) = resolve_config(&config_path).unwrap();
    assert_eq!(
        fs::canonicalize(&config_root).unwrap(),
        fs::canonicalize(root).unwrap()
    );

    let (x, y) = generate_blobs(1200, 4, 3, 7).unwrap();
    write_raw_csv(&resolve_path(root, &cfg.data.raw_path), &x, &y).unwrap();

    let prepared = prepare_data(&cfg, root).unwrap();
    assert_eq!(
        (
            prepared.counts.train,
            prepared.counts.val,
            prepared.counts.test
        ),
        (720, 240, 240)
    );

    let output = train_model(&cfg, root).unwrap();
    assert!(output.checkpoint_path.exists());
    assert!(resolve_path(root, &cfg.output.train_metrics).exists());
    assert!(
        output.report.metadata.val_accuracy > 0.8,
        "val accuracy {}",
        output.report.metadata.val_accuracy
    );

    let checkpoint = Checkpoint::load(&output.checkpoint_path).unwrap();
    assert_eq!(checkpoint.model.n_features(), 4);
    assert_eq!(
        checkpoint.metadata.best_epoch,
        output.report.metadata.best_epoch
    );
    assert!(checkpoint.std.iter().all(|value| *value > 0.0));

    let processed_dir = resolve_path(root, &cfg.data.processed_dir);
    let scaler = load_scaler(&processed_dir).unwrap();
    assert_eq!(scaler.mean.len(), 4);

    let test = load_split(&processed_dir.join("test.json")).unwrap();
    let report = evaluate_model(&checkpoint.model, test.x.view(), &test.y).unwrap();
    assert!(report.accuracy > 0.8, "test accuracy {}", report.accuracy);
    assert_eq!(report.n_samples, 240);
    assert_eq!(report.confusion_matrix.len(), 3);
    assert_eq!(report.confusion_matrix.iter().flatten().sum::<usize>(), 240);

    let probs = checkpoint.predict_proba(test.x.slice(s![..5, ..])).unwrap();
    for row in probs.rows() {
        let sum: f64 = row.iter().sum();
        assert!((sum - 1.0).abs() < 1e-9);
    }
}

#[test]
fn checkpoint_roundtrip_and_csv_inference() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    assert!(Checkpoint::load(&root.join("missing.json")).is_err());

    let model = SoftmaxRegression::init(2, 2, 0.0, 0).unwrap();
    let metadata = CheckpointMetadata {
        n_features: 2,
        n_classes: 2,
        l2: 0.0,
        seed: 0,
        best_epoch: 5,
        val_loss: 0.25,
        val_accuracy: 0.9,
    };
    let checkpoint = Checkpoint::new(model, vec![1.0, 2.0], vec![1.0, 1.0], metadata).unwrap();
    let path = root.join("model.json");
    checkpoint.save(&path).unwrap();

    let loaded = Checkpoint::load(&path).unwrap();
    assert_eq!(loaded.metadata, checkpoint.metadata);
    assert_eq!(
        loaded.model.as_softmax().unwrap().w,
        checkpoint.model.as_softmax().unwrap().w
    );

    let input_path = root.join("input.csv");
    fs::write(&input_path, "f0,f1,extra\n0.0,1.0,a\n2.0,3.0,b\n").unwrap();
    let rows = read_features_csv(&input_path, 2).unwrap();
    let result = predict(&loaded, rows.view(), Some(1)).unwrap();
    assert_eq!(result.len(), 1);
    assert!(result[0].prediction < 2);
    let probability_sum: f64 = result[0].probabilities.iter().sum();
    assert!((probability_sum - 1.0).abs() < 1e-4);

    let from_csv = predict_from_csv(&loaded, &input_path, None).unwrap();
    assert_eq!(from_csv.len(), 2);
    assert!(read_features_csv(&input_path, 3).is_err());

    // A checkpoint whose metadata does not match its weights must be rejected.
    let bad_path = root.join("bad.json");
    fs::write(
        &bad_path,
        r#"{"weights":[[1.0,2.0]],"bias":[0.0],"l2":0.0,"mean":[0.0],"std":[1.0],"metadata":{"n_features":1,"n_classes":2,"l2":0.0,"seed":0,"best_epoch":1,"val_loss":0.1,"val_accuracy":0.5}}"#,
    )
    .unwrap();
    assert!(Checkpoint::load(&bad_path).is_err());
}

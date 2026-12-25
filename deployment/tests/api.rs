use std::fs;
use std::path::{Path, PathBuf};

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use axum::response::Response;
use axum::Router;
use hana::models::checkpoint::{Checkpoint, CheckpointMetadata};
use hana::models::softmax_regression::SoftmaxRegression;
use hana_api::{build_router, AppState};
use ndarray::{array, Array2};
use serde_json::{json, Value};
use tower::ServiceExt;

fn softmax_checkpoint(weights: Vec<f64>, bias: [f64; 3], val_accuracy: f64) -> Checkpoint {
    let w = Array2::from_shape_vec((4, 3), weights).unwrap();
    let model = SoftmaxRegression {
        w,
        b: array![bias[0], bias[1], bias[2]],
        l2: 0.0,
    };
    let metadata = CheckpointMetadata {
        n_features: 4,
        n_classes: 3,
        l2: 0.0,
        seed: 0,
        best_epoch: 1,
        val_loss: 0.5,
        val_accuracy,
    };
    Checkpoint::new(model, vec![0.0; 4], vec![1.0; 4], metadata).unwrap()
}

fn demo_checkpoint() -> Checkpoint {
    softmax_checkpoint(
        vec![
            0.1, -0.2, 0.05, 0.3, 0.0, -0.1, -0.05, 0.2, 0.15, 0.02, -0.03, 0.04,
        ],
        [0.0, 0.0, 0.0],
        0.6,
    )
}

fn demo_state(loaded: bool) -> AppState {
    AppState::from_checkpoint(
        PathBuf::from("demo-checkpoint.json"),
        loaded.then(demo_checkpoint),
    )
}

async fn json_body(response: Response) -> Value {
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

fn json_request(method: &str, uri: &str, body: &str) -> Request<Body> {
    Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_owned()))
        .unwrap()
}

fn get_request(uri: &str) -> Request<Body> {
    Request::builder().uri(uri).body(Body::empty()).unwrap()
}

fn predict_request(body: &str) -> Request<Body> {
    json_request("POST", "/predict", body)
}

async fn send(app: &Router, request: Request<Body>) -> Response {
    app.clone().oneshot(request).await.unwrap()
}

async fn send_with_headers(
    app: &Router,
    method: &str,
    uri: &str,
    body: Option<&str>,
    headers: &[(&str, &str)],
) -> Response {
    let mut builder = Request::builder().method(method).uri(uri);
    if body.is_some() {
        builder = builder.header("content-type", "application/json");
    }
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    let body = body
        .map(|text| Body::from(text.to_owned()))
        .unwrap_or_else(Body::empty);
    app.clone()
        .oneshot(builder.body(body).unwrap())
        .await
        .unwrap()
}

async fn prediction_for(app: &Router, features: &[f64]) -> usize {
    let body = json!({ "features": [features] }).to_string();
    let response = send(app, predict_request(&body)).await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = json_body(response).await;
    body["predictions"][0].as_u64().unwrap() as usize
}

#[tokio::test]
async fn health_and_predict_routes_work() {
    let app = build_router(demo_state(true));

    let response = send(&app, get_request("/health")).await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = json_body(response).await;
    assert_eq!(body["status"], "ok");
    assert_eq!(body["model_loaded"], true);
    assert_eq!(body["model_type"], "softmax_regression");

    let request = predict_request(r#"{"features":[[0.1,0.2,0.3,0.4],[1.0,-1.0,0.5,2.0]]}"#);
    let response = send(&app, request).await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = json_body(response).await;
    let predictions = body["predictions"].as_array().unwrap();
    assert_eq!(predictions.len(), 2);
    for prediction in predictions {
        assert!(prediction.as_u64().unwrap() < 3);
    }
    for row in body["probabilities"].as_array().unwrap() {
        let sum: f64 = row
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_f64().unwrap())
            .sum();
        assert!((sum - 1.0).abs() < 1e-9);
    }

    let response = send(&app, predict_request(r#"{"features":[[0.1,0.2]]}"#)).await;
    assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let body = json_body(response).await;
    assert_eq!(body["detail"], "Expected 4 features per row");

    let response = send(&app, predict_request(r#"{"features":[]}"#)).await;
    assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);

    let too_many_rows = format!(
        r#"{{"features":[{}]}}"#,
        vec!["[0.1,0.2,0.3,0.4]"; 257].join(",")
    );
    let response = send(&app, predict_request(&too_many_rows)).await;
    assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let body = json_body(response).await;
    assert_eq!(body["detail"], "features must contain at most 256 rows");

    let response = send(
        &app,
        predict_request(r#"{"features":[[0.1,"bad",0.3,0.4]]}"#),
    )
    .await;
    assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
}

#[tokio::test]
async fn predict_without_checkpoint_returns_503() {
    let app = build_router(demo_state(false));
    let response = send(&app, predict_request(r#"{"features":[[0.1,0.2,0.3,0.4]]}"#)).await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test]
async fn batch_endpoint_accepts_more_rows_than_predict() {
    let app = build_router(demo_state(true));

    let rows_300: Vec<Vec<f64>> = vec![vec![0.1, 0.2, 0.3, 0.4]; 300];
    let body = json!({ "features": rows_300 }).to_string();

    let response = send(&app, predict_request(&body)).await;
    assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let error = json_body(response).await;
    assert_eq!(error["detail"], "features must contain at most 256 rows");

    let response = send(&app, json_request("POST", "/predict/batch", &body)).await;
    assert_eq!(response.status(), StatusCode::OK);
    let result = json_body(response).await;
    assert_eq!(result["predictions"].as_array().unwrap().len(), 300);
    assert_eq!(result["probabilities"].as_array().unwrap().len(), 300);

    let rows_too_many: Vec<Vec<f64>> = vec![vec![0.1, 0.2, 0.3, 0.4]; 4097];
    let body = json!({ "features": rows_too_many }).to_string();
    let response = send(&app, json_request("POST", "/predict/batch", &body)).await;
    assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let error = json_body(response).await;
    assert_eq!(error["detail"], "features must contain at most 4096 rows");
}

#[tokio::test]
async fn uploaded_tabular_dataset_is_prepared_and_trained_in_isolated_workspace() {
    let dir = tempfile::tempdir().unwrap();
    fs::create_dir_all(dir.path().join("configs")).unwrap();
    fs::create_dir_all(dir.path().join("models/checkpoints")).unwrap();
    fs::write(
        dir.path().join("configs/train.json"),
        r#"{
          "seed": 42,
          "data": {"n_samples": 40, "n_features": 2, "n_classes": 2, "val_size": 0.2, "test_size": 0.2, "raw_path": "data/raw/input.csv", "processed_dir": "data/processed"},
          "model": {"kind": "softmax_regression", "l2": 0.001},
          "training": {"epochs": 5, "learning_rate": 0.1, "batch_size": 8},
          "output": {"checkpoint": "models/checkpoints/best.json", "train_metrics": "reports/metrics/train_metrics.json"}
        }"#,
    )
    .unwrap();
    fs::write(
        dir.path().join("models/checkpoints/best.json"),
        "preserve-existing-checkpoint",
    )
    .unwrap();

    let mut csv = String::from("f0,f1,target\n");
    for index in 0..20 {
        csv.push_str(&format!(
            "{:.3},{:.3},0\n",
            index as f64 * 0.01,
            index as f64 * 0.02
        ));
    }
    for index in 0..20 {
        csv.push_str(&format!(
            "{:.3},{:.3},1\n",
            4.0 + index as f64 * 0.01,
            4.0 + index as f64 * 0.02
        ));
    }

    let state = demo_state(false).with_root(dir.path());
    let app = build_router(state);
    let upload = Request::builder()
        .method("POST")
        .uri("/api/datasets/upload?filename=demo.csv&n_features=2&n_classes=2&val_size=0.2&test_size=0.2")
        .header("content-type", "text/csv")
        .body(Body::from(csv))
        .unwrap();
    let response = send(&app, upload).await;
    assert_eq!(response.status(), StatusCode::OK);
    let prepared = json_body(response).await;
    assert_eq!(prepared["training_ready"], true);
    assert_eq!(prepared["counts"]["train"], 24);
    assert_eq!(prepared["counts"]["val"], 8);
    assert_eq!(prepared["counts"]["test"], 8);
    let dataset_id = prepared["dataset_id"].as_str().unwrap();

    let response = send(&app, get_request("/api/training/status")).await;
    assert_eq!(response.status(), StatusCode::OK);
    let status = json_body(response).await;
    assert_eq!(status["running"], false);
    assert_eq!(status["epoch_streaming"], false);

    let response = send(&app, get_request("/api/datasets")).await;
    assert_eq!(response.status(), StatusCode::OK);
    let inventory = json_body(response).await;
    let uploaded = inventory["uploaded_datasets"].as_array().unwrap();
    assert_eq!(uploaded.len(), 1);
    assert_eq!(uploaded[0]["dataset_id"], dataset_id);
    assert_eq!(uploaded[0]["source_filename"], "demo.csv");
    assert_eq!(uploaded[0]["version"], prepared["version"]);
    assert_eq!(uploaded[0]["train"], 24);

    let train = json_request(
        "POST",
        "/api/training/run",
        &json!({ "dataset_id": dataset_id, "model_kind": "softmax_regression" }).to_string(),
    );
    let response = send(&app, train).await;
    assert_eq!(response.status(), StatusCode::OK);
    let trained = json_body(response).await;
    assert_eq!(trained["report"]["model_type"], "softmax_regression");
    assert_eq!(trained["served"], false);
    let experiment_id = trained["experiment_id"].as_str().unwrap();
    assert!(Path::new(trained["checkpoint"].as_str().unwrap()).exists());
    let experiment_path = dir
        .path()
        .join("reports/metrics")
        .join(format!("{experiment_id}.json"));
    assert!(experiment_path.exists());
    assert_eq!(
        fs::read_to_string(dir.path().join("models/checkpoints/best.json")).unwrap(),
        "preserve-existing-checkpoint"
    );

    let evaluate = json_request(
        "POST",
        "/api/evaluation/run",
        &json!({ "dataset_id": dataset_id, "experiment_id": experiment_id }).to_string(),
    );
    let response = send(&app, evaluate).await;
    assert_eq!(response.status(), StatusCode::OK);
    let evaluated = json_body(response).await;
    assert_eq!(evaluated["split"], "test");
    assert_eq!(evaluated["report"]["n_samples"], 8);
    assert!(evaluated["report"]["accuracy"].as_f64().is_some());
    assert!(Path::new(evaluated["report_path"].as_str().unwrap()).exists());
    assert_eq!(evaluated["experiment_id"], experiment_id);
    let saved_experiment: Value =
        serde_json::from_slice(&fs::read(&experiment_path).unwrap()).unwrap();
    assert_eq!(saved_experiment["status"], "evaluated");
    assert_eq!(saved_experiment["evaluation"]["n_samples"], 8);
    let response = send(&app, get_request("/api/experiments")).await;
    assert_eq!(response.status(), StatusCode::OK);
    let reports = json_body(response).await;
    assert!(reports["reports"]
        .as_array()
        .unwrap()
        .iter()
        .any(|item| item["name"] == experiment_id));
}

#[tokio::test]
async fn model_builder_preserves_existing_specs_and_multimodal_assets_are_staged_not_trainable() {
    let dir = tempfile::tempdir().unwrap();
    let app = build_router(demo_state(false).with_root(dir.path()));

    let spec = json!({
        "name": "vision-baseline",
        "model_kind": "neural_network",
        "n_features": 4,
        "n_classes": 2,
        "epochs": 12,
        "learning_rate": 0.01,
        "batch_size": 8,
        "seed": 7
    })
    .to_string();
    let response = send(&app, json_request("POST", "/api/model-specs", &spec)).await;
    assert_eq!(response.status(), StatusCode::OK);
    let saved = json_body(response).await;
    assert_eq!(saved["spec"]["status"], "configuration_only");
    let spec_path = dir.path().join("configs/model_specs/vision-baseline.json");
    let original = fs::read(&spec_path).unwrap();

    let response = send(&app, json_request("POST", "/api/model-specs", &spec)).await;
    assert_eq!(response.status(), StatusCode::CONFLICT);
    assert_eq!(fs::read(&spec_path).unwrap(), original);

    let upload = Request::builder()
        .method("POST")
        .uri("/api/data/assets?filename=sample.png&modality=image")
        .header("content-type", "application/octet-stream")
        .body(Body::from(vec![137, 80, 78, 71, 13, 10, 26, 10]))
        .unwrap();
    let response = send(&app, upload).await;
    assert_eq!(response.status(), StatusCode::OK);
    let asset = json_body(response).await;
    assert_eq!(asset["modality"], "image");
    assert_eq!(asset["training_ready"], false);
    assert_eq!(asset["status"], "stored_unprocessed");

    let response = send(&app, get_request("/api/data/assets")).await;
    assert_eq!(response.status(), StatusCode::OK);
    let inventory = json_body(response).await;
    assert_eq!(inventory["count"], 1);
}

#[tokio::test]
async fn api_key_auth_protects_predict_and_metrics_but_not_health() {
    let app = build_router(demo_state(true).with_api_key(Some("secret-key".into())));
    let body = r#"{"features":[[0.1,0.2,0.3,0.4]]}"#;

    let response = send(&app, get_request("/health")).await;
    assert_eq!(response.status(), StatusCode::OK);

    let response = send(&app, predict_request(body)).await;
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    let error = json_body(response).await;
    assert!(error["detail"]
        .as_str()
        .unwrap()
        .contains("Missing API key"));

    let response = send_with_headers(
        &app,
        "POST",
        "/predict",
        Some(body),
        &[("x-api-key", "wrong")],
    )
    .await;
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

    let response = send_with_headers(
        &app,
        "POST",
        "/predict",
        Some(body),
        &[("x-api-key", "secret-key")],
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);

    let response = send_with_headers(
        &app,
        "POST",
        "/predict",
        Some(body),
        &[("authorization", "Bearer secret-key")],
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);

    let response = send(&app, get_request("/metrics")).await;
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

    let response = send_with_headers(
        &app,
        "GET",
        "/metrics",
        None,
        &[("x-api-key", "secret-key")],
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);

    let response = send(&app, get_request("/api/overview")).await;
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn metrics_endpoint_counts_requests_and_predictions() {
    let app = build_router(demo_state(true));

    let response = send(&app, get_request("/health")).await;
    assert_eq!(response.status(), StatusCode::OK);
    let two_rows = r#"{"features":[[0.1,0.2,0.3,0.4],[0.4,0.3,0.2,0.1]]}"#;
    let response = send(&app, predict_request(two_rows)).await;
    assert_eq!(response.status(), StatusCode::OK);
    // A failed request still counts as a request and an error.
    let response = send(&app, predict_request(r#"{"features":[]}"#)).await;
    assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);

    let response = send(&app, get_request("/metrics")).await;
    assert_eq!(response.status(), StatusCode::OK);
    let metrics = json_body(response).await;
    assert!(metrics["requests_total"].as_u64().unwrap() >= 3);
    assert!(metrics["errors_total"].as_u64().unwrap() >= 1);
    assert_eq!(metrics["predictions_total"], 2);
    assert_eq!(metrics["model"]["loaded"], true);
    assert_eq!(
        metrics["model"]["served"]["model_type"],
        "softmax_regression"
    );
    assert_eq!(metrics["routes"]["/predict"]["requests"], 2);
    assert_eq!(metrics["routes"]["/predict"]["errors"], 1);
    assert!(metrics["latency_ms"]["max"].as_u64().is_some());
}

#[tokio::test]
async fn registry_register_activate_and_rollback_updates_served_model() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let cp1 = softmax_checkpoint(vec![0.0; 12], [20.0, 0.0, 0.0], 0.6);
    let cp2 = softmax_checkpoint(vec![0.0; 12], [0.0, 20.0, 0.0], 0.9);
    let path1 = root.join("cp1.json");
    let path2 = root.join("cp2.json");
    cp1.save(&path1).unwrap();
    cp2.save(&path2).unwrap();

    let state = AppState::from_checkpoint(root.join("models/checkpoints/best.json"), Some(cp1))
        .with_root(root)
        .with_registry_dir(root.join("models/registry"));
    let app = build_router(state);
    let query = [0.5, 0.1, -0.2, 0.3];
    assert_eq!(prediction_for(&app, &query).await, 0);

    let register1 =
        json!({ "name": "demo", "checkpoint": path1.to_string_lossy(), "serve": true }).to_string();
    let response = send(&app, json_request("POST", "/models", &register1)).await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = json_body(response).await;
    assert_eq!(body["registered"]["version"], 1);
    assert_eq!(body["served"]["version"], 1);
    assert_eq!(body["served"]["model_type"], "softmax_regression");
    assert_eq!(prediction_for(&app, &query).await, 0);

    let register2 =
        json!({ "name": "demo", "checkpoint": path2.to_string_lossy(), "serve": true }).to_string();
    let response = send(&app, json_request("POST", "/models", &register2)).await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = json_body(response).await;
    assert_eq!(body["registered"]["version"], 2);
    assert_eq!(prediction_for(&app, &query).await, 1);

    let response = send(&app, json_request("POST", "/models/demo/rollback", "")).await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = json_body(response).await;
    assert_eq!(body["rolled_back_to"]["version"], 1);
    assert_eq!(body["served"]["version"], 1);
    assert_eq!(prediction_for(&app, &query).await, 0);

    let response = send(
        &app,
        json_request("POST", "/models/demo/activate", r#"{"version":2}"#),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = json_body(response).await;
    assert_eq!(body["served"]["version"], 2);
    assert_eq!(prediction_for(&app, &query).await, 1);

    let response = send(
        &app,
        json_request("POST", "/models/demo/activate", r#"{"version":99}"#),
    )
    .await;
    assert_eq!(response.status(), StatusCode::NOT_FOUND);

    let response = send(&app, get_request("/models")).await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = json_body(response).await;
    assert_eq!(body["models"].as_array().unwrap().len(), 1);
    assert_eq!(body["models"][0]["name"], "demo");
    assert_eq!(body["models"][0]["active_version"], 2);
    assert_eq!(body["models"][0]["versions"].as_array().unwrap().len(), 2);
    assert_eq!(body["served"]["version"], 2);

    let response = send(&app, get_request("/api/models")).await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = json_body(response).await;
    assert_eq!(body["models"][0]["name"], "demo");
    assert_eq!(body["served"]["model_name"], "demo");

    let response = send(&app, get_request("/health")).await;
    let body = json_body(response).await;
    assert_eq!(body["model_loaded"], true);
    assert_eq!(body["served"]["version"], 2);

    let bad_name = json!({ "name": "../evil", "checkpoint": path1.to_string_lossy() }).to_string();
    let response = send(&app, json_request("POST", "/models", &bad_name)).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);

    let response = send(&app, json_request("POST", "/models/missing/rollback", "")).await;
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
}

fn write_file(path: &Path, content: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, content).unwrap();
}

fn dashboard_fixture(root: &Path) {
    write_file(
        &root.join("data/processed/manifest.json"),
        &json!({
            "version": "abc123def456",
            "created_at": 1_700_000_000u64,
            "raw_file": "data/raw/dataset.csv",
            "raw_sha256": "deadbeef",
            "format": "csv",
            "n_features": 4,
            "n_classes": 3,
            "seed": 42,
            "val_size": 0.2,
            "test_size": 0.2,
            "n_rows_raw": 100,
            "n_rows_used": 90,
            "dropped_missing_rows": 10,
            "clipped_values": 0,
            "train": 54,
            "val": 18,
            "test": 18,
            "features": ["f0", "f1", "f2", "f3"]
        })
        .to_string(),
    );
    write_file(
        &root.join("data/processed/versions/abc123def456.json"),
        &fs::read_to_string(root.join("data/processed/manifest.json")).unwrap(),
    );
    write_file(
        &root.join("data/processed/quality_report.json"),
        &json!({
            "n_rows": 90,
            "n_features": 4,
            "missing_total": 10,
            "missing_by_column": { "f0": 10 },
            "duplicate_rows": 0,
            "outlier_total": 0,
            "class_counts": { "0": 30, "1": 30, "2": 30 },
            "constant_columns": [],
            "features": {
                "f0": { "count": 90, "mean": 0.0, "std": 1.0, "min": -3.0, "max": 3.0, "q1": -0.7, "median": 0.0, "q3": 0.7, "lower_fence": -2.8, "upper_fence": 2.8, "outliers": 0 }
            }
        })
        .to_string(),
    );
    write_file(
        &root.join("reports/metrics/train_metrics.json"),
        &json!({
            "model_type": "softmax_regression",
            "n_features": 4,
            "n_classes": 3,
            "l2": 0.001,
            "seed": 42,
            "best_epoch": 3,
            "val_loss": 0.2,
            "val_accuracy": 0.9,
            "epochs_run": 5,
            "early_stopped": true,
            "dataset_version": "abc123def456",
            "history": [
                { "epoch": 1, "train_loss": 1.0, "val_loss": 0.8, "val_accuracy": 0.5 },
                { "epoch": 2, "train_loss": 0.6, "val_loss": 0.4, "val_accuracy": 0.8 }
            ]
        })
        .to_string(),
    );
    write_file(
        &root.join("reports/metrics/test_metrics.json"),
        &json!({
            "n_samples": 18,
            "loss": 0.25,
            "accuracy": 0.9,
            "confusion_matrix": [[5, 1, 0], [0, 6, 1], [0, 0, 5]],
            "per_class": { "0": { "precision": 1.0, "recall": 0.83, "f1": 0.91, "support": 6 } },
            "roc_auc_macro": 0.95,
            "pr_auc_macro": 0.93,
            "per_class_auc": { "0": { "roc_auc": 0.95, "pr_auc": 0.93 } },
            "model_type": "softmax_regression",
            "split": "data/processed/test.json"
        })
        .to_string(),
    );
    write_file(&root.join("configs/train.json"), r#"{"seed":42}"#);
}

#[tokio::test]
async fn dashboard_api_and_static_assets_serve_workspace_data() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    dashboard_fixture(root);

    let state = AppState::from_checkpoint(root.join("models/checkpoints/best.json"), None)
        .with_root(root)
        .with_registry_dir(root.join("models/registry"));
    let app = build_router(state);

    let response = send(&app, get_request("/api/overview")).await;
    assert_eq!(response.status(), StatusCode::OK);
    let overview = json_body(response).await;
    assert_eq!(overview["model_loaded"], false);
    assert_eq!(overview["dataset"]["current"]["version"], "abc123def456");
    assert_eq!(overview["dataset"]["versions_count"], 1);
    assert_eq!(overview["dataset"]["quality"]["missing_total"], 10);
    assert_eq!(overview["training"]["best_epoch"], 3);
    assert_eq!(overview["training"]["val_accuracy"], 0.9);
    assert_eq!(overview["evaluation"]["accuracy"], 0.9);
    assert_eq!(overview["extras"]["has_tuning"], false);
    assert_eq!(overview["config"]["seed"], 42);
    assert!(overview["extras"]["experiments_count"].as_u64().unwrap() >= 2);

    let response = send(&app, get_request("/api/datasets")).await;
    assert_eq!(response.status(), StatusCode::OK);
    let datasets = json_body(response).await;
    assert_eq!(datasets["current"]["n_rows_used"], 90);
    assert_eq!(datasets["versions"].as_array().unwrap().len(), 1);
    assert_eq!(datasets["quality"]["features"]["f0"]["count"], 90);

    let response = send(&app, get_request("/api/datasets/quality")).await;
    assert_eq!(response.status(), StatusCode::OK);
    let quality = json_body(response).await;
    assert_eq!(quality["n_rows"], 90);

    let response = send(&app, get_request("/api/training")).await;
    assert_eq!(response.status(), StatusCode::OK);
    let training = json_body(response).await;
    assert_eq!(training["train"]["history"].as_array().unwrap().len(), 2);
    assert!(training["tuning"].is_null());

    let response = send(&app, get_request("/api/evaluation")).await;
    assert_eq!(response.status(), StatusCode::OK);
    let evaluation = json_body(response).await;
    assert_eq!(evaluation["test"]["accuracy"], 0.9);
    assert!(evaluation["cv"].is_null());

    let response = send(&app, get_request("/api/experiments")).await;
    assert_eq!(response.status(), StatusCode::OK);
    let experiments = json_body(response).await;
    let reports = experiments["reports"].as_array().unwrap();
    assert!(reports
        .iter()
        .any(|report| report["name"] == "test_metrics"));
    let test_report = reports
        .iter()
        .find(|report| report["name"] == "test_metrics")
        .unwrap();
    assert_eq!(test_report["summary"]["type"], "softmax_regression");

    let response = send(&app, get_request("/api/experiments/test_metrics")).await;
    assert_eq!(response.status(), StatusCode::OK);
    let experiment = json_body(response).await;
    assert_eq!(experiment["data"]["accuracy"], 0.9);

    let response = send(&app, get_request("/api/experiments/bad.name")).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);

    let response = send(&app, get_request("/api/experiments/missing_report")).await;
    assert_eq!(response.status(), StatusCode::NOT_FOUND);

    let response = send(&app, get_request("/api/models")).await;
    assert_eq!(response.status(), StatusCode::OK);
    let models = json_body(response).await;
    assert!(models["models"].as_array().unwrap().is_empty());
    assert!(models["served"].is_null());

    let response = send(&app, get_request("/api/config")).await;
    assert_eq!(response.status(), StatusCode::OK);
    let config = json_body(response).await;
    assert_eq!(config["config"]["seed"], 42);

    let response = send(&app, get_request("/")).await;
    assert_eq!(response.status(), StatusCode::OK);
    let html = String::from_utf8(
        to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    assert!(html.contains("Hana · Model Studio"));
    assert!(html.contains("/assets/app.js"));
    assert!(html.contains("data-view=\"input\""));
    assert!(html.contains("data-view=\"workflow\""));
    assert!(html.contains("data-view=\"language\""));
    assert!(html.contains("data-view=\"chat\""));

    let response = send(&app, get_request("/assets/app.js")).await;
    assert_eq!(response.status(), StatusCode::OK);
    let content_type = response
        .headers()
        .get("content-type")
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();
    assert!(content_type.contains("javascript"));
    let js = String::from_utf8(
        to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    assert!(js.contains("/api/overview"));
    assert!(js.contains("dataset-upload-form"));
    assert!(js.contains("/api/training/run"));
    assert!(js.contains("/api/evaluation/run"));
    assert!(js.contains("/api/language/train"));
    assert!(js.contains("/api/language/generate"));
    assert!(js.contains("Bigram là baseline"));
    assert!(js.contains("transformer-train-form"));
    assert!(js.contains("/api/language/transformer/train"));
    assert!(js.contains("/api/language/transformer/generate"));
    assert!(js.contains("causal multi-head self-attention"));
    assert!(js.contains("Hana Results Chat"));

    let response = send(&app, get_request("/assets/style.css")).await;
    assert_eq!(response.status(), StatusCode::OK);
    let content_type = response
        .headers()
        .get("content-type")
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();
    assert!(content_type.contains("text/css"));
}

#[tokio::test]
async fn language_model_trains_from_scratch_saves_isolated_checkpoint_and_generates() {
    let temp = tempfile::tempdir().unwrap();
    let state = demo_state(false).with_root(temp.path());
    let app = build_router(state);
    let body = json!({
        "documents": [
            "hana hoc ai va hana hoc rust",
            "hana hoc ai va hana hoc rust"
        ],
        "epochs": 12,
        "learning_rate": 0.08,
        "hidden_size": 12,
        "max_vocab": 32,
        "seed": 9
    });
    let response = send(
        &app,
        json_request("POST", "/api/language/train", &body.to_string()),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let trained = json_body(response).await;
    assert_eq!(trained["trained_from_scratch"], true);
    assert_eq!(trained["report"]["validation_documents"], 1);
    assert!(trained["report"]["validation_pairs"].as_u64().unwrap() > 0);
    assert!(trained["report"]["history"][0]["validation_loss"]
        .as_f64()
        .is_some());
    assert!(trained["report"]["history"][0]["validation_perplexity"]
        .as_f64()
        .is_some());
    let model_id = trained["model_id"].as_str().unwrap();
    assert!(temp
        .path()
        .join("models/language")
        .join(format!("{model_id}.json"))
        .is_file());
    assert!(!temp.path().join("models/checkpoints/best.json").exists());

    let request = json!({
        "model_id": model_id,
        "prompt": "hana",
        "max_new_tokens": 5,
        "temperature": 0.8,
        "seed": 4
    });
    let response = send(
        &app,
        json_request("POST", "/api/language/generate", &request.to_string()),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let generated = json_body(response).await;
    assert_eq!(generated["model_id"], model_id);
    assert!(generated["generated_text"].as_str().is_some());

    let response = send(&app, get_request("/api/language")).await;
    assert_eq!(response.status(), StatusCode::OK);
    let status = json_body(response).await;
    assert_eq!(status["trained_from_scratch"], true);
    assert_eq!(status["validation_split"], "document_level");
    assert_eq!(status["latest"]["model_id"], model_id);
}

#[tokio::test]
async fn language_model_rejects_single_document_without_validation_holdout() {
    let temp = tempfile::tempdir().unwrap();
    let app = build_router(demo_state(false).with_root(temp.path()));
    let body = json!({
        "documents": ["only one document"],
        "epochs": 2,
        "learning_rate": 0.05,
        "hidden_size": 8,
        "max_vocab": 32,
        "seed": 9
    });
    let response = send(
        &app,
        json_request("POST", "/api/language/train", &body.to_string()),
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn transformer_trains_from_random_initialization_saves_checkpoint_and_generates() {
    let temp = tempfile::tempdir().unwrap();
    let app = build_router(demo_state(false).with_root(temp.path()));
    let body = json!({
        "documents": [
            "hana hoc ai va lap trinh",
            "hana hoc rust va he thong",
            "mo hinh ngon ngu tu du lieu",
            "attention hoc ngu canh",
            "lap trinh rust voi hana"
        ],
        "epochs": 2,
        "learning_rate": 0.003,
        "d_model": 8,
        "n_heads": 2,
        "n_layers": 2,
        "max_seq_len": 8,
        "ff_hidden_size": 16,
        "max_vocab": 160,
        "seed": 23
    });
    let response = send(
        &app,
        json_request("POST", "/api/language/transformer/train", &body.to_string()),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let trained = json_body(response).await;
    assert_eq!(trained["trained_from_scratch"], true);
    assert_eq!(
        trained["report"]["architecture"],
        "2_block_decoder_only_causal_multi_head_attention"
    );
    assert_eq!(trained["report"]["n_layers"], 2);
    assert!(trained["report"]["parameter_count"].as_u64().unwrap() > 0);
    assert!(trained["report"]["validation_examples"].as_u64().unwrap() > 0);
    assert!(trained["report"]["history"][0]["validation_loss"]
        .as_f64()
        .is_some());
    let model_id = trained["model_id"].as_str().unwrap();
    let checkpoint_path = temp
        .path()
        .join("models/language/transformer")
        .join(format!("{model_id}.json"));
    assert!(checkpoint_path.is_file());
    assert!(!temp.path().join("models/checkpoints/best.json").exists());

    let request = json!({
        "model_id": model_id,
        "prompt": "hana hoc",
        "max_new_tokens": 4,
        "temperature": 0.8,
        "seed": 3
    });
    let response = send(
        &app,
        json_request(
            "POST",
            "/api/language/transformer/generate",
            &request.to_string(),
        ),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let generated = json_body(response).await;
    assert_eq!(generated["model_id"], model_id);
    assert_eq!(generated["model_type"], "hana_transformer_decoder");
    assert_eq!(generated["n_layers"], 2);
    assert!(generated["generated_text"].as_str().is_some());

    let response = send(&app, get_request("/api/language")).await;
    assert_eq!(response.status(), StatusCode::OK);
    let status = json_body(response).await;
    assert_eq!(status["latest_transformer"]["model_id"], model_id);
    assert_eq!(status["transformer_trained_from_scratch"], true);

    let mut legacy_request = body.clone();
    legacy_request.as_object_mut().unwrap().remove("n_layers");
    legacy_request["epochs"] = json!(1);
    let response = send(
        &app,
        json_request(
            "POST",
            "/api/language/transformer/train",
            &legacy_request.to_string(),
        ),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let legacy_trained = json_body(response).await;
    assert_eq!(legacy_trained["report"]["n_layers"], 1);
}

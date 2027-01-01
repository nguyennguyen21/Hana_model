use std::fs;
use std::path::{Path, PathBuf};

use axum::body::{to_bytes, Body};
use axum::extract::ConnectInfo;
use axum::http::{Request, StatusCode};
use axum::response::Response;
use axum::Router;
use hana::models::checkpoint::{Checkpoint, CheckpointMetadata};
use hana::models::softmax_regression::SoftmaxRegression;
use hana_api::{build_router, AppState};
use ndarray::{array, Array2};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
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

const TEST_REVIEWER_TOKEN: &str = "integration-test-reviewer-token-0123456789abcdef";

fn reviewer_app(root: &Path) -> Router {
    build_router(
        demo_state(false)
            .with_root(root)
            .with_reviewer_token("integration-test-reviewer", TEST_REVIEWER_TOKEN),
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

async fn send_transformer_training(app: &Router, uri: &str, body: &str) -> Response {
    for _ in 0..2500 {
        let response = send(app, json_request("POST", uri, body)).await;
        if response.status() != StatusCode::CONFLICT {
            return response;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    panic!("Transformer training remained busy for too long");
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

async fn send_reviewer(app: &Router, uri: &str, body: &str) -> Response {
    send_with_headers(
        app,
        "POST",
        uri,
        Some(body),
        &[("x-hana-reviewer-token", TEST_REVIEWER_TOKEN)],
    )
    .await
}

async fn send_raw_upload(
    app: &Router,
    uri: &str,
    bytes: Vec<u8>,
    api_key: Option<&str>,
) -> Response {
    let mut builder = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/octet-stream");
    if let Some(key) = api_key {
        builder = builder.header("x-api-key", key);
    }
    app.clone()
        .oneshot(builder.body(Body::from(bytes)).unwrap())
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
    let original_csv_bytes = csv.as_bytes().to_vec();

    let state = demo_state(false).with_root(dir.path());
    let app = build_router(state);
    let worker_state = demo_state(false).with_root(dir.path());
    let worker_task = tokio::spawn(async move {
        hana_api::run_worker_service(worker_state).await.unwrap();
    });
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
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
    assert_eq!(prepared["quality_assessment"]["status"], "clean");
    assert_eq!(
        prepared["quality_assessment"]["requires_human_review"],
        false
    );
    let dataset_id = prepared["dataset_id"].as_str().unwrap();
    assert_eq!(
        fs::read(prepared["raw_file"].as_str().unwrap()).unwrap(),
        original_csv_bytes,
        "uploaded source CSV must remain byte-for-byte unchanged"
    );
    assert!(dir
        .path()
        .join("data/workspaces")
        .join(dataset_id)
        .join("processed/quality_assessment.json")
        .is_file());
    let processed = dir
        .path()
        .join("data/workspaces")
        .join(dataset_id)
        .join("processed");
    assert!(processed.join("data_repair_report.json").is_file());
    assert!(processed.join("repair_manifest.json").is_file());
    assert!(processed.join("cleaned_dataset.csv").is_file());
    assert_eq!(prepared["data_repair"]["total_records"], 40);
    assert_eq!(prepared["data_repair"]["affected_records"], 0);
    let repair_manifest_path = processed.join("repair_manifest.json");
    let repair_manifest: Value =
        serde_json::from_slice(&fs::read(&repair_manifest_path).unwrap()).unwrap();
    let assessment: Value =
        serde_json::from_slice(&fs::read(processed.join("quality_assessment.json")).unwrap())
            .unwrap();
    let manifest_bytes = fs::read(&repair_manifest_path).unwrap();
    let manifest_hash = format!("{:x}", Sha256::digest(&manifest_bytes));
    assert_eq!(assessment["repair_manifest_sha256"], manifest_hash);
    assert_eq!(
        assessment["repair_findings_applied"],
        repair_manifest["applied_repairs"]
    );
    assert_eq!(
        assessment["repair_findings_requires_review"],
        repair_manifest["requires_review"]
    );
    assert_eq!(
        repair_manifest["source_to_cleaned_record_mapping"]
            .as_array()
            .unwrap()
            .len(),
        40
    );
    assert!(repair_manifest["applied_repair_mapping"]
        .as_array()
        .unwrap()
        .is_empty());

    let detail_response = send(
        &app,
        get_request(&format!(
            "/api/datasets/{dataset_id}/repair-report?limit=1&offset=0"
        )),
    )
    .await;
    assert_eq!(detail_response.status(), StatusCode::OK);
    let detail = json_body(detail_response).await;
    assert_eq!(detail["findings_count"], 0);
    assert_eq!(detail["returned"], 0);
    assert_eq!(detail["limit"], 1);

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
        &json!({ "dataset_id": dataset_id, "request_id": "test-training-idempotency-001", "model_kind": "softmax_regression", "auto": true, "epochs": 2 }).to_string(),
    );
    let response = send(&app, train).await;
    assert_eq!(response.status(), StatusCode::OK);
    let trained = json_body(response).await;
    assert_eq!(trained["report"]["model_type"], "softmax_regression");
    assert_eq!(trained["served"], false);
    assert_eq!(trained["auto_config"]["enabled"], true);
    assert_eq!(trained["auto_config"]["workload"], "tabular_training");
    assert_eq!(trained["auto_config"]["selected"]["epochs"], 2);
    assert_eq!(trained["auto_config"]["overrides"][0], "epochs");
    let replay = json_request(
        "POST", "/api/training/run",
        &json!({ "dataset_id": dataset_id, "request_id": "test-training-idempotency-001", "model_kind": "softmax_regression", "auto": true, "epochs": 2 }).to_string(),
    );
    let replay_response = send(&app, replay).await;
    assert_eq!(replay_response.status(), StatusCode::OK);
    let replayed = json_body(replay_response).await;
    assert_eq!(replayed["experiment_id"], trained["experiment_id"]);
    let mismatched_replay = json_request(
        "POST",
        "/api/training/run",
        &json!({ "dataset_id": dataset_id, "request_id": "test-training-idempotency-001", "model_kind": "softmax_regression", "auto": true, "epochs": 3 }).to_string(),
    );
    let mismatch_response = send(&app, mismatched_replay).await;
    assert_eq!(mismatch_response.status(), StatusCode::CONFLICT);
    let jobs_dir = dir.path().join("data/training/jobs");
    assert_eq!(fs::read_dir(&jobs_dir).unwrap().count(), 1);

    // Queued training returns immediately and can be polled independently of
    // the HTTP request that submitted it.
    let queued = json_request(
        "POST",
        "/api/training/queue",
        &json!({ "dataset_id": dataset_id, "request_id": "test-training-queue-001", "model_kind": "softmax_regression", "auto": true, "epochs": 2 }).to_string(),
    );
    let queued_response = send(&app, queued).await;
    assert_eq!(queued_response.status(), StatusCode::ACCEPTED);
    let queued_body = json_body(queued_response).await;
    assert_eq!(queued_body["request_id"], "test-training-queue-001");
    assert_eq!(queued_body["status"], "queued");
    assert_eq!(
        queued_body["status_url"],
        "/api/training/jobs/test-training-queue-001"
    );
    let mut queued_detail = Value::Null;
    for _ in 0..300 {
        let response = send(
            &app,
            get_request("/api/training/jobs/test-training-queue-001"),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        queued_detail = json_body(response).await;
        if queued_detail["status"] == "succeeded" || queued_detail["status"] == "failed" {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    assert_eq!(
        queued_detail["status"], "succeeded",
        "queued job: {queued_detail}"
    );
    assert_eq!(queued_detail["stage"], "completed");
    assert!(queued_detail["result"]["experiment_id"].as_str().is_some());
    let queued_replay = json_request(
        "POST",
        "/api/training/queue",
        &json!({ "dataset_id": dataset_id, "request_id": "test-training-queue-001", "model_kind": "softmax_regression", "auto": true, "epochs": 2 }).to_string(),
    );
    let queued_replay_response = send(&app, queued_replay).await;
    assert_eq!(queued_replay_response.status(), StatusCode::OK);
    let queued_replay_body = json_body(queued_replay_response).await;
    assert_eq!(queued_replay_body["status"], "succeeded");
    assert_eq!(queued_replay_body["idempotent_replay"], true);

    let status_response = send(&app, get_request("/api/training/status")).await;
    let status = json_body(status_response).await;
    assert_eq!(status["jobs"][0]["status"], "succeeded");
    assert_eq!(status["jobs"][0]["retry_count"], 0);
    let detail_response = send(
        &app,
        get_request("/api/training/jobs/test-training-idempotency-001"),
    )
    .await;
    assert_eq!(detail_response.status(), StatusCode::OK);
    let detail = json_body(detail_response).await;
    assert_eq!(detail["request_id"], "test-training-idempotency-001");
    assert_eq!(detail["status"], "succeeded");
    assert_eq!(detail["result"]["experiment_id"], trained["experiment_id"]);
    let missing_job = send(
        &app,
        get_request("/api/training/jobs/missing-training-job-001"),
    )
    .await;
    assert_eq!(missing_job.status(), StatusCode::NOT_FOUND);
    let invalid_job = send(&app, get_request("/api/training/jobs/../secret")).await;
    assert_ne!(invalid_job.status(), StatusCode::OK);
    assert_eq!(status["recovery_policy"]["resume_supported"], false);
    assert_eq!(status["recovery_policy"]["http_retry"]["max_attempts"], 2);
    assert_eq!(status["recovery_policy"]["http_retry"]["backoff_ms"], 2000);
    assert_eq!(
        status["recovery_policy"]["training_retry"]["enabled"],
        false
    );
    worker_task.abort();
    fs::write(
        jobs_dir.join("interrupted-training-job-001.json"),
        serde_json::to_vec(&json!({
            "request_id": "interrupted-training-job-001",
            "status": "running",
            "stage": "training",
            "created_at": 1,
            "updated_at": 1
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        jobs_dir.join("queued-across-api-restart-001.json"),
        serde_json::to_vec(&json!({
            "request_id": "queued-across-api-restart-001",
            "job_type": "tabular_training",
            "status": "queued",
            "stage": "queued",
            "created_at": 1,
            "updated_at": 1
        }))
        .unwrap(),
    )
    .unwrap();
    let restarted_app = build_router(demo_state(false).with_root(dir.path()));
    let restarted_status = send(&restarted_app, get_request("/api/training/status")).await;
    assert_eq!(restarted_status.status(), StatusCode::OK);
    let restarted_status = json_body(restarted_status).await;
    let completed_job = restarted_status["jobs"]
        .as_array()
        .unwrap()
        .iter()
        .find(|job| job["request_id"] == "test-training-idempotency-001")
        .unwrap();
    assert_eq!(completed_job["status"], "succeeded");
    let recovered_job = send(
        &restarted_app,
        get_request("/api/training/jobs/interrupted-training-job-001"),
    )
    .await;
    assert_eq!(recovered_job.status(), StatusCode::OK);
    let recovered_job = json_body(recovered_job).await;
    assert_eq!(recovered_job["status"], "running");
    assert_ne!(recovered_job["stage"], "startup_recovery");
    let queued_after_api_restart = send(
        &restarted_app,
        get_request("/api/training/jobs/queued-across-api-restart-001"),
    )
    .await;
    assert_eq!(queued_after_api_restart.status(), StatusCode::OK);
    assert_eq!(
        json_body(queued_after_api_restart).await["status"],
        "queued"
    );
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
async fn non_finite_upload_is_blocked_with_row_diagnostics_and_immutable_raw_source() {
    let dir = tempfile::tempdir().unwrap();
    fs::create_dir_all(dir.path().join("configs")).unwrap();
    fs::write(
        dir.path().join("configs/train.json"),
        r#"{
          "seed": 42,
          "data": {"n_samples": 10, "n_features": 1, "n_classes": 2, "val_size": 0.2, "test_size": 0.2, "raw_path": "data/raw/input.csv", "processed_dir": "data/processed", "missing": "median"},
          "model": {"kind": "softmax_regression", "l2": 0.001},
          "training": {"epochs": 2, "learning_rate": 0.1, "batch_size": 4},
          "output": {"checkpoint": "models/checkpoints/best.json", "train_metrics": "reports/metrics/train_metrics.json"}
        }"#,
    )
    .unwrap();
    let mut csv = String::from("f0,target\nNaN,0\n");
    for _ in 0..4 {
        csv.push_str("1.0,0\n");
    }
    for _ in 0..5 {
        csv.push_str("2.0,1\n");
    }
    let original = csv.as_bytes().to_vec();
    let app = build_router(demo_state(false).with_root(dir.path()));
    let upload = Request::builder()
        .method("POST")
        .uri("/api/datasets/upload?filename=non-finite.csv&n_features=1&n_classes=2")
        .header("content-type", "text/csv")
        .body(Body::from(csv))
        .unwrap();
    let response = send(&app, upload).await;
    assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let error_body = json_body(response).await;

    let workspace_root = dir.path().join("data/workspaces");
    let workspace = fs::read_dir(&workspace_root)
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let dataset_id = workspace.file_name().unwrap().to_string_lossy();
    assert!(error_body["detail"]
        .as_str()
        .unwrap()
        .contains(dataset_id.as_ref()));
    assert!(error_body["detail"]
        .as_str()
        .unwrap()
        .contains("repair-report"));
    let raw_file = fs::read_dir(dir.path().join("data/raw/tabular/none/general/uploads"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    assert_eq!(fs::read(raw_file).unwrap(), original);
    let processed = workspace.join("processed");
    let report: Value =
        serde_json::from_slice(&fs::read(processed.join("data_repair_report.json")).unwrap())
            .unwrap();
    assert!(report["diagnostics"]
        .as_array()
        .unwrap()
        .iter()
        .any(|finding| {
            finding["issue_code"] == "non_finite_value"
                && finding["record_index"] == 1
                && finding["source_line"] == 2
                && finding["column"] == "f0"
                && finding["repair_status"] == "requires_review"
        }));
    let assessment: Value =
        serde_json::from_slice(&fs::read(processed.join("quality_assessment.json")).unwrap())
            .unwrap();
    assert_eq!(assessment["status"], "blocked");
    assert_eq!(assessment["requires_human_review"], true);
    assert_eq!(assessment["repair_findings_applied"], 0);
}

#[tokio::test]
async fn median_repair_creates_auditable_cleaned_copy_and_paginated_report() {
    let dir = tempfile::tempdir().unwrap();
    fs::create_dir_all(dir.path().join("configs")).unwrap();
    fs::write(
        dir.path().join("configs/train.json"),
        r#"{
          "seed": 42,
          "data": {"n_samples": 10, "n_features": 1, "n_classes": 2, "val_size": 0.2, "test_size": 0.2, "raw_path": "data/raw/input.csv", "processed_dir": "data/processed", "missing": "median"},
          "model": {"kind": "softmax_regression", "l2": 0.001},
          "training": {"epochs": 2, "learning_rate": 0.1, "batch_size": 4},
          "output": {"checkpoint": "models/checkpoints/best.json", "train_metrics": "reports/metrics/train_metrics.json"}
        }"#,
    )
    .unwrap();
    let csv = String::from(
        "f0,target\n,0\n1.0,0\n3.0,0\n5.0,0\n7.0,0\n2.0,1\n4.0,1\n6.0,1\n8.0,1\n10.0,1\n",
    );
    let original = csv.as_bytes().to_vec();
    let app = build_router(demo_state(false).with_root(dir.path()));
    let upload = Request::builder()
        .method("POST")
        .uri("/api/datasets/upload?filename=repair.csv&n_features=1&n_classes=2")
        .header("content-type", "text/csv")
        .body(Body::from(csv.clone()))
        .unwrap();
    let response = send(&app, upload).await;
    assert_eq!(response.status(), StatusCode::OK);
    let prepared = json_body(response).await;
    let dataset_id = prepared["dataset_id"].as_str().unwrap();
    let raw_path = PathBuf::from(prepared["raw_file"].as_str().unwrap());
    assert_eq!(fs::read(raw_path).unwrap(), original);
    let workspace = dir.path().join("data/workspaces").join(dataset_id);
    let processed = workspace.join("processed");
    let cleaned = fs::read_to_string(processed.join("cleaned_dataset.csv")).unwrap();
    assert!(cleaned.starts_with("f0,target\n5,0\n"));
    let report: Value =
        serde_json::from_slice(&fs::read(processed.join("data_repair_report.json")).unwrap())
            .unwrap();
    assert_eq!(report["applied_count"], 1);
    assert_eq!(report["diagnostics"][0]["record_index"], 1);
    assert_eq!(report["diagnostics"][0]["source_line"], 2);
    assert_eq!(report["diagnostics"][0]["repair_status"], "applied");
    let manifest_bytes = fs::read(processed.join("repair_manifest.json")).unwrap();
    let manifest: Value = serde_json::from_slice(&manifest_bytes).unwrap();
    assert_eq!(manifest["applied_repairs"], 1);
    assert_eq!(
        manifest["applied_repair_mapping"].as_array().unwrap().len(),
        1
    );
    assert_eq!(
        manifest["source_to_cleaned_record_mapping"][0]["cleaned_record_index"],
        1
    );
    let assessment: Value =
        serde_json::from_slice(&fs::read(processed.join("quality_assessment.json")).unwrap())
            .unwrap();
    assert_eq!(assessment["repair_findings_applied"], 1);
    assert_eq!(
        assessment["repair_manifest_sha256"],
        format!("{:x}", Sha256::digest(&manifest_bytes))
    );

    let detail = send(
        &app,
        get_request(&format!(
            "/api/datasets/{dataset_id}/repair-report?limit=1&offset=0"
        )),
    )
    .await;
    assert_eq!(detail.status(), StatusCode::OK);
    let detail = json_body(detail).await;
    assert_eq!(detail["returned"], 1);
    assert_eq!(detail["diagnostics"][0]["issue_code"], "missing_value");
    let invalid_limit = send(
        &app,
        get_request(&format!(
            "/api/datasets/{dataset_id}/repair-report?limit=501"
        )),
    )
    .await;
    assert_eq!(invalid_limit.status(), StatusCode::BAD_REQUEST);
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
    assert_eq!(asset["detected_format"], "png");
    assert_eq!(asset["processing_state"], "awaiting_decoder");
    assert_eq!(asset["capability"], "recognized_and_staged");
    assert_eq!(
        asset["source_sha256"],
        format!("{:x}", Sha256::digest([137, 80, 78, 71, 13, 10, 26, 10]))
    );

    // A matching extension alone is not enough to register an asset.
    for (uri, bytes) in [
        (
            "/api/data/assets?filename=spoof.png&modality=image",
            b"not a png".to_vec(),
        ),
        (
            "/api/data/assets?filename=broken.json&modality=text",
            b"{broken json".to_vec(),
        ),
        (
            "/api/data/assets?filename=broken.jsonl&modality=text",
            b"{\"ok\":true}\nnot-json\n".to_vec(),
        ),
        (
            "/api/data/assets?filename=broken.txt&modality=text",
            vec![0xff, 0xfe],
        ),
    ] {
        let response = send_raw_upload(&app, uri, bytes, None).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{uri}");
    }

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
    assert!(html.contains("Hana AI · Tự động hóa"));
    assert!(html.contains("/assets/app.js"));
    assert!(html.contains("data-view=\"input\""));
    assert!(html.contains("data-view=\"monitor\""));
    assert!(html.contains("data-view=\"chat\""));
    assert!(!html.contains("data-view=\"overview\""));
    assert!(html.contains("data-view=\"corpus\""));
    assert!(!html.contains("data-view=\"images\""));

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
    assert!(js.contains("/api/training/queue"));
    assert!(js.contains("queueAndWaitForTraining"));
    assert!(js.contains("queueAndWaitForEvaluation"));
    assert!(js.contains("resume-experimental-sft"));
    assert!(js.contains("Hana Worker độc lập"));
    assert!(js.contains("worker_online"));
    assert!(js.contains("PRIMARY_VIEWS = new Set("));
    assert!(js.contains("renderLanguageOperations"));
    assert!(js.contains("MONITOR_REFRESH_MS = 5000"));
    assert!(js.contains("renderCorpusReviewForm"));
    assert!(js.contains("review-corpus-record"));
    assert!(js.contains("bulk-approve-corpus"));
    assert!(js.contains("Bạn xác nhận đã đọc và kiểm tra TỪNG mẫu"));
    assert!(js.contains("corpus-review-form"));
    assert!(js.contains("Phê duyệt"));
    assert!(js.contains("needs_revision"));
    assert!(js.contains("Lịch sử kiểm duyệt"));
    assert!(js.contains("Kiểm tra tự động"));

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
        "max_vocab": 256,
        "batch_size": 2,
        "seed": 23
    });
    let response =
        send_transformer_training(&app, "/api/language/transformer/train", &body.to_string()).await;
    assert_eq!(response.status(), StatusCode::OK);
    let trained = json_body(response).await;
    assert_eq!(trained["trained_from_scratch"], true);
    assert_eq!(
        trained["report"]["architecture"],
        "2_block_decoder_only_causal_multi_head_attention"
    );
    assert_eq!(trained["report"]["n_layers"], 2);
    assert_eq!(trained["report"]["batch_size"], 2);
    assert_eq!(trained["report"]["cpu_parallel_workers"], 2);
    assert!(
        trained["report"]["estimated_peak_training_bytes"]
            .as_u64()
            .unwrap()
            > trained["report"]["estimated_persistent_model_bytes"]
                .as_u64()
                .unwrap()
    );
    // Sequence training: updates count full-sequence batches, while
    // training_examples counts supervised target tokens.
    assert!(trained["report"]["optimizer_updates"].as_u64().unwrap() > 0);
    assert!(
        trained["report"]["optimizer_updates"].as_u64().unwrap()
            <= trained["report"]["training_examples"].as_u64().unwrap() * 2
    );
    assert_eq!(
        trained["report"]["trained_steps"].as_u64().unwrap(),
        trained["report"]["training_examples"].as_u64().unwrap() * 2
    );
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
    let response = send_transformer_training(
        &app,
        "/api/language/transformer/train",
        &legacy_request.to_string(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let legacy_trained = json_body(response).await;
    assert_eq!(legacy_trained["report"]["n_layers"], 1);
}

#[tokio::test]
async fn instruction_model_direct_sft_is_isolated_from_production_chat() {
    let temp = tempfile::tempdir().unwrap();
    let app = build_router(demo_state(false).with_root(temp.path()));
    let body = json!({
        "records": [
            {"instruction":"Chào Hana","response":"Xin chào bạn"},
            {"instruction":"Bạn tên gì","response":"Tôi tên Hana"},
            {"instruction":"Bạn làm gì","response":"Tôi học từ dữ liệu"},
            {"instruction":"Giải thích AI","response":"AI là trí tuệ nhân tạo"},
            {"instruction":"Giải thích Rust","input":"Trong lập trình","response":"Rust là ngôn ngữ lập trình"},
            {"instruction":"Bạn giúp gì","response":"Tôi giúp giải thích kiến thức"}
        ],
        "epochs": 2,
        "learning_rate": 0.003,
        "d_model": 8,
        "n_heads": 2,
        "n_layers": 1,
        "max_seq_len": 64,
        "ff_hidden_size": 16,
        "max_vocab": 256,
        "seed": 91
    });
    let response = send_transformer_training(
        &app,
        "/api/language/transformer/chat/train",
        &body.to_string(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let trained = json_body(response).await;
    assert_eq!(trained["trained_from_scratch"], true);
    assert_eq!(trained["loss_scope"], "assistant_response_tokens_only");
    assert_eq!(
        trained["training_mode"],
        "experimental_unverified_direct_sft"
    );
    assert_eq!(trained["promoted_to_production"], false);
    assert_eq!(
        trained["report"]["task_type"],
        "assistant_only_instruction_finetuning"
    );
    assert!(trained["report"]["training_examples"].as_u64().unwrap() > 0);
    let model_id = trained["model_id"].as_str().unwrap();
    let checkpoint_path = temp
        .path()
        .join("models/language/chat")
        .join(format!("{model_id}.json"));
    assert!(checkpoint_path.is_file());
    assert!(!temp
        .path()
        .join("models/language/chat/latest.json")
        .exists());
    assert!(!temp.path().join("models/checkpoints/best.json").exists());
    assert!(!temp
        .path()
        .join("models/language/transformer")
        .join(format!("{model_id}.json"))
        .exists());

    let request = json!({"model_id": model_id, "message":"Chào Hana", "max_new_tokens":8, "temperature":0.7, "seed":4});
    let response = send(
        &app,
        json_request(
            "POST",
            "/api/language/transformer/chat/generate",
            &request.to_string(),
        ),
    )
    .await;
    assert_eq!(response.status(), StatusCode::CONFLICT);
    let blocked = json_body(response).await;
    assert!(blocked["detail"]
        .as_str()
        .unwrap_or_default()
        .contains("experimental"));

    let knowledge = json!({"title":"Hana local knowledge","publisher":"Hana project",
        "source_url":"https://example.org/hana-knowledge","license":"CC-BY-4.0",
        "license_url":"https://creativecommons.org/licenses/by/4.0/",
        "content":"Hana là trợ lý tiếng Việt. Xin chào Hana là lời chào dùng để bắt đầu cuộc trò chuyện với Hana."});
    let response = send(
        &app,
        json_request("POST", "/api/language/knowledge", &knowledge.to_string()),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let knowledge = json_body(response).await;
    let document_id = knowledge["document_id"].as_str().unwrap();
    let response = send(
        &app,
        json_request(
            "POST",
            &format!("/api/language/knowledge/{document_id}/review"),
            &json!({"approved":true,"reviewer":"teacher"}).to_string(),
        ),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);

    let retrieval = send(
        &app,
        json_request(
            "POST",
            "/api/language/knowledge/search",
            &json!({"query":"Xin chào Hana","top_k":4}).to_string(),
        ),
    )
    .await;
    assert_eq!(retrieval.status(), StatusCode::OK);
    assert_eq!(json_body(retrieval).await["count"], 1);

    let grounded_set = json!({
        "name":"Grounded citation evaluation",
        "cases":[
            {"instruction":"Dựa trên tài liệu đã duyệt, Hana là gì?","expected_response":"Hana là trợ lý tiếng Việt.","expected_source_urls":["https://example.org/hana-knowledge"],"required_terms":["trợ lý tiếng Việt"],"require_citation":true},
            {"instruction":"Hãy chào người dùng bằng tiếng Việt.","expected_response":"Xin chào!"}
        ]
    });
    let created_eval = send(
        &app,
        json_request(
            "POST",
            "/api/language/evaluation-sets",
            &grounded_set.to_string(),
        ),
    )
    .await;
    assert_eq!(created_eval.status(), StatusCode::OK);
    let created_eval = json_body(created_eval).await;
    assert_eq!(created_eval["grounded_case_count"], 1);
    let grounded_run = send(
        &app,
        json_request(
            "POST",
            &format!(
                "/api/language/evaluation-sets/{}/run",
                created_eval["evaluation_set_id"].as_str().unwrap()
            ),
            &json!({"model_id":model_id,"use_rag":true,"max_new_tokens":8,"temperature":0.7,"seed":12}).to_string(),
        ),
    )
    .await;
    assert_eq!(grounded_run.status(), StatusCode::OK);
    let grounded_run = json_body(grounded_run).await;
    assert_eq!(grounded_run["citation_required_cases"], 1);
    assert_eq!(grounded_run["citation_retrieval_hit_count"], 1);
    assert_eq!(grounded_run["grounding_scored_cases"], 1);
    assert!(
        grounded_run["results"][0]["retrieved_citations"]
            .as_array()
            .unwrap()
            .len()
            > 0
    );
    assert!(grounded_run["grounding_scope"]
        .as_str()
        .unwrap()
        .contains("does not verify semantic entailment"));

    let created = send(
        &app,
        json_request(
            "POST",
            "/api/language/conversations",
            r#"{"title":"Kiểm thử chat"}"#,
        ),
    )
    .await;
    assert_eq!(created.status(), StatusCode::OK);
    let conversation = json_body(created).await;
    let conversation_id = conversation["conversation_id"].as_str().unwrap();
    let first_turn = send(
        &app,
        json_request(
            "POST",
            &format!("/api/language/conversations/{conversation_id}/messages"),
            &json!({"message":"Làm tiếp phần đó","model_id":model_id,"max_new_tokens":2,"temperature":0.7}).to_string(),
        ),
    )
    .await;
    assert_eq!(first_turn.status(), StatusCode::CONFLICT);

    let second_turn = send(
        &app,
        json_request(
            "POST",
            &format!("/api/language/conversations/{conversation_id}/messages"),
            &json!({"message":"Xin chào Hana","model_id":model_id,"max_new_tokens":2,"temperature":0.7,"seed":4}).to_string(),
        ),
    )
    .await;
    assert_eq!(second_turn.status(), StatusCode::CONFLICT);
    for index in 0..4 {
        let turn = send(
            &app,
            json_request(
                "POST",
                &format!("/api/language/conversations/{conversation_id}/messages"),
                &json!({"message":format!("Câu hỏi tiếp theo {index}"),"model_id":model_id,"max_new_tokens":2,"temperature":0.7,"seed":index+5}).to_string(),
            ),
        )
        .await;
        assert_eq!(turn.status(), StatusCode::CONFLICT);
    }
    let saved = send(
        &app,
        get_request(&format!("/api/language/conversations/{conversation_id}")),
    )
    .await;
    assert_eq!(saved.status(), StatusCode::OK);
    let saved = json_body(saved).await;
    assert!(saved["messages"].as_array().unwrap().is_empty());

    let response = send(&app, get_request("/api/language")).await;
    assert_eq!(response.status(), StatusCode::OK);
    let status = json_body(response).await;
    assert_eq!(status["latest_instruction"], Value::Null);
    assert_eq!(
        status["conversation_pipeline"]["latest_instruction_available"],
        false
    );
}

#[tokio::test]
async fn instruction_dataset_upload_deduplicates_versions_and_trains_by_dataset_id() {
    let temp = tempfile::tempdir().unwrap();
    let app = build_router(demo_state(false).with_root(temp.path()));
    let worker_state = demo_state(false).with_root(temp.path());
    let worker_task = tokio::spawn(async move {
        hana_api::run_worker_service(worker_state).await.unwrap();
    });
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    let jsonl = concat!(
        "{\"instruction\":\"Chào Hana\",\"response\":\"Xin chào bạn\"}\n",
        "{\"instruction\":\"  CHA\u{0300}O   HANA \",\"response\":\"XIN CHA\u{0300}O BẠN\"}\n",
        "{\"instruction\":\"Bạn tên gì?\",\"input\":\"\",\"response\":\"Tôi là Hana\"}\n",
        "{\"instruction\":\"Giải thích AI\",\"response\":\"AI là trí tuệ nhân tạo\"}\n",
        "{\"instruction\":\"Bạn tên gì?\",\"input\":\"\",\"response\":\"Tên của tôi là Hana\"}\n"
    );
    let upload = Request::builder()
        .method("POST")
        .uri("/api/language/datasets/upload?filename=hana-dialogues.jsonl")
        .header("content-type", "application/x-ndjson")
        .body(Body::from(jsonl))
        .unwrap();
    let response = send(&app, upload).await;
    assert_eq!(response.status(), StatusCode::OK);
    let dataset = json_body(response).await;
    assert_eq!(dataset["record_count"], 4);
    assert_eq!(dataset["duplicate_count"], 1);
    assert_eq!(dataset["status"], "validated");
    assert_eq!(dataset["source_sha256"].as_str().unwrap().len(), 64);
    let dataset_id = dataset["dataset_id"].as_str().unwrap();
    assert!(temp
        .path()
        .join("data/language/instruction")
        .join(dataset_id)
        .join("source.jsonl")
        .is_file());
    assert!(temp
        .path()
        .join("data/language/instruction")
        .join(dataset_id)
        .join("records.jsonl")
        .is_file());

    let response = send(&app, get_request("/api/language/datasets")).await;
    assert_eq!(response.status(), StatusCode::OK);
    let inventory = json_body(response).await;
    assert_eq!(inventory["count"], 1);
    assert_eq!(inventory["datasets"][0]["dataset_id"], dataset_id);

    let response = send(
        &app,
        get_request(&format!(
            "/api/language/datasets/{dataset_id}?offset=0&limit=2&q=Hana"
        )),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let detail = json_body(response).await;
    assert_eq!(detail["integrity"]["verified"], true);
    assert_eq!(detail["pagination"]["total"], 3);
    assert_eq!(detail["records"].as_array().unwrap().len(), 2);
    assert_eq!(detail["quality"]["record_count"], 4);

    let train_body = json!({
        "dataset_id": dataset_id,
        "epochs": 1,
        "learning_rate": 0.003,
        "d_model": 8,
        "n_heads": 2,
        "n_layers": 1,
        "max_seq_len": 48,
        "ff_hidden_size": 16,
        "max_vocab": 256,
        "seed": 12
    });
    let response = send_transformer_training(
        &app,
        "/api/language/transformer/chat/train",
        &train_body.to_string(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let trained = json_body(response).await;
    assert_eq!(trained["trained_from_scratch"], true);
    assert!(trained["report"]["training_examples"].as_u64().unwrap() > 0);
    assert!(!temp.path().join("models/checkpoints/best.json").exists());

    let response = send(&app, get_request("/api/language/training-history")).await;
    assert_eq!(response.status(), StatusCode::OK);
    let history = json_body(response).await;
    assert_eq!(history["count"], 1);
    assert_eq!(history["runs"][0]["dataset_id"], dataset_id);
    assert_eq!(
        history["runs"][0]["dataset_records_sha256"],
        dataset["records_sha256"]
    );

    let edit_body = json!({
        "record": {"instruction":"Bạn tên gì?","input":"","response":"Tôi là Hana, trợ lý học từ dữ liệu."},
        "approved": true
    });
    let response = send(
        &app,
        json_request(
            "POST",
            &format!("/api/language/datasets/{dataset_id}/records/1"),
            &edit_body.to_string(),
        ),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let edited = json_body(response).await;
    let child_id = edited["dataset"]["dataset_id"].as_str().unwrap();
    assert_eq!(edited["dataset"]["parent_dataset_id"], dataset_id);
    assert_eq!(edited["dataset"]["version_number"], 2);
    assert_eq!(edited["dataset"]["reviewed_indices"][0], 1);
    assert_eq!(edited["immutable_parent"], dataset_id);
    assert_eq!(
        fs::read(
            temp.path()
                .join("data/language/instruction")
                .join(dataset_id)
                .join("source.jsonl")
        )
        .unwrap(),
        jsonl.as_bytes()
    );

    let split_body = json!({"validation_fraction":0.2,"seed":31415});
    let response = send(
        &app,
        json_request(
            "POST",
            &format!("/api/language/datasets/{child_id}/splits"),
            &split_body.to_string(),
        ),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let split = json_body(response).await;
    assert_eq!(
        split["train_count"].as_u64().unwrap() + split["validation_count"].as_u64().unwrap(),
        4
    );
    assert_eq!(split["seed"], 31415);
    let train_indices = split["train_indices"].as_array().unwrap();
    let validation_indices = split["validation_indices"].as_array().unwrap();
    let same_prompt_indices = [1u64, 3u64];
    assert!(
        same_prompt_indices.iter().all(|index| train_indices
            .iter()
            .any(|value| value.as_u64() == Some(*index)))
            || same_prompt_indices.iter().all(|index| validation_indices
                .iter()
                .any(|value| value.as_u64() == Some(*index)))
    );
    let mut train_body_with_split = train_body.clone();
    train_body_with_split["dataset_id"] = json!(child_id);
    train_body_with_split["split_id"] = split["split_id"].clone();
    let response = send_transformer_training(
        &app,
        "/api/language/transformer/chat/train",
        &train_body_with_split.to_string(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let split_trained = json_body(response).await;
    assert_eq!(
        split_trained["report"]["validation_documents"],
        split["validation_count"]
    );

    let parent_model_id = split_trained["model_id"].as_str().unwrap();
    let parent_checkpoint = temp
        .path()
        .join("models/language/chat")
        .join(format!("{parent_model_id}.json"));
    let parent_checkpoint_before = fs::read(&parent_checkpoint).unwrap();
    let resume_body = json!({
        "dataset_id": child_id,
        "split_id": split["split_id"],
        "additional_epochs": 1
    });
    let response = send_transformer_training(
        &app,
        &format!("/api/language/transformer/chat/candidates/{parent_model_id}/resume"),
        &resume_body.to_string(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let resumed = json_body(response).await;
    assert_eq!(resumed["parent_model_id"], parent_model_id);
    assert_eq!(
        resumed["training_mode"],
        "experimental_unverified_sft_resume_v1"
    );
    assert_eq!(resumed["promoted_to_production"], false);
    assert_eq!(resumed["report"]["history"].as_array().unwrap().len(), 2);
    assert_eq!(
        fs::read(&parent_checkpoint).unwrap(),
        parent_checkpoint_before
    );
    assert!(std::path::Path::new(resumed["checkpoint"].as_str().unwrap()).is_file());
    let resumed_model_id = resumed["model_id"].as_str().unwrap();
    let response = send(
        &app,
        json_request(
            "POST",
            &format!("/api/language/transformer/chat/candidates/{resumed_model_id}/connect"),
            "{}",
        ),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let connected = json_body(response).await;
    assert_eq!(connected["connected"], true);
    assert_eq!(connected["model_id"], resumed_model_id);
    assert_eq!(connected["production_promoted"], false);

    let queued_resume_body = json!({
        "dataset_id": child_id,
        "split_id": split["split_id"],
        "additional_epochs": 1,
        "request_id": "resume-queue-test-001"
    });
    let response = send_transformer_training(
        &app,
        &format!("/api/language/transformer/chat/candidates/{parent_model_id}/resume/queue"),
        &queued_resume_body.to_string(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::ACCEPTED);
    let accepted = json_body(response).await;
    assert_eq!(accepted["request_id"], "resume-queue-test-001");
    assert_eq!(accepted["job_type"], "instruction_sft_resume");
    assert_eq!(accepted["automatic_retry"], false);
    let mut queued_job = Value::Null;
    for _ in 0..200 {
        let response = send(
            &app,
            get_request("/api/training/jobs/resume-queue-test-001"),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        queued_job = json_body(response).await;
        if queued_job["status"] == "succeeded" || queued_job["status"] == "failed" {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    }
    assert_eq!(queued_job["status"], "succeeded", "{queued_job}");
    assert_eq!(queued_job["stage"], "completed");
    assert_eq!(queued_job["result"]["parent_model_id"], parent_model_id);
    assert_eq!(queued_job["result"]["promoted_to_production"], false);
    assert_eq!(
        fs::read(&parent_checkpoint).unwrap(),
        parent_checkpoint_before
    );
    let response = send_transformer_training(
        &app,
        &format!("/api/language/transformer/chat/candidates/{parent_model_id}/resume/queue"),
        &queued_resume_body.to_string(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let replay = json_body(response).await;
    assert_eq!(replay["idempotent_replay"], true);
    assert_eq!(
        replay["result"]["model_id"],
        queued_job["result"]["model_id"]
    );

    let invalid_queued_resume = json!({
        "dataset_id": child_id,
        "split_id": "split-missing-for-queued-job",
        "additional_epochs": 1,
        "request_id": "resume-queue-fail-001"
    });
    let response = send_transformer_training(
        &app,
        &format!("/api/language/transformer/chat/candidates/{parent_model_id}/resume/queue"),
        &invalid_queued_resume.to_string(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::ACCEPTED);
    let mut failed_job = Value::Null;
    for _ in 0..200 {
        let response = send(
            &app,
            get_request("/api/training/jobs/resume-queue-fail-001"),
        )
        .await;
        failed_job = json_body(response).await;
        if failed_job["status"] == "succeeded" || failed_job["status"] == "failed" {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    }
    assert_eq!(failed_job["status"], "failed");
    assert_eq!(failed_job["automatic_retry"], false);
    assert_eq!(
        failed_job["failure_classification"],
        "instruction_sft_resume_failed"
    );
    assert!(failed_job["error"]
        .as_str()
        .unwrap()
        .contains("Split manifest not found"));
    let invalid_resume_body = json!({
        "dataset_id": child_id,
        "split_id": "split-does-not-exist",
        "additional_epochs": 1
    });
    let response = send_transformer_training(
        &app,
        &format!("/api/language/transformer/chat/candidates/{parent_model_id}/resume"),
        &invalid_resume_body.to_string(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::NOT_FOUND);

    let eval_body = json!({"name":"Vietnamese held-out smoke evaluation","partition":"test","cases":[
        {"category":"conversation","instruction":"Chào Hana","expected_response":"Xin chào bạn","source_reference":"authored://conversation-case-1","scoring_rubric":"Đúng ngữ cảnh, tiếng Việt tự nhiên."},
        {"category":"multi_turn_memory","conversation_id":"memory-smoke-1","turn_index":0,"instruction":"Tên trợ lý là Hana.","expected_response":"Tôi đã hiểu.","source_reference":"authored://multi-turn-case-1-turn-0"},
        {"category":"multi_turn_memory","conversation_id":"memory-smoke-1","turn_index":1,"instruction":"Tên trợ lý là gì?","expected_response":"Hana","source_reference":"authored://multi-turn-case-1-turn-1"}
    ]});
    let response = send(
        &app,
        json_request(
            "POST",
            "/api/language/evaluation-sets",
            &eval_body.to_string(),
        ),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let evaluation_set = json_body(response).await;
    assert_eq!(evaluation_set["training_eligible"], false);
    assert_eq!(evaluation_set["partition"], "test");
    assert_eq!(evaluation_set["benchmark_version"], 1);
    assert_eq!(evaluation_set["category_counts"]["conversation"], 1);
    assert_eq!(evaluation_set["category_counts"]["multi_turn_memory"], 2);
    let evaluation_set_id = evaluation_set["evaluation_set_id"].as_str().unwrap();
    let invalid_turns = json!({"name":"Invalid multi-turn ordering","partition":"validation","cases":[
        {"category":"multi_turn_memory","conversation_id":"bad-order","turn_index":0,"instruction":"Lượt đầu","expected_response":"Đã hiểu."},
        {"category":"multi_turn_memory","conversation_id":"bad-order","turn_index":2,"instruction":"Lượt sau","expected_response":"Đã hiểu."}
    ]});
    let response = send(
        &app,
        json_request(
            "POST",
            "/api/language/evaluation-sets",
            &invalid_turns.to_string(),
        ),
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let run_body = json!({"model_id":split_trained["model_id"],"max_new_tokens":8,"temperature":0.7,"seed":44});
    let mut queued_eval_body = run_body.clone();
    queued_eval_body["request_id"] = json!("evaluation-queue-test-001");
    let response = send(
        &app,
        json_request(
            "POST",
            &format!("/api/language/evaluation-sets/{evaluation_set_id}/queue"),
            &queued_eval_body.to_string(),
        ),
    )
    .await;
    assert_eq!(response.status(), StatusCode::ACCEPTED);
    let accepted_eval = json_body(response).await;
    assert_eq!(accepted_eval["job_type"], "model_evaluation");
    assert_eq!(accepted_eval["automatic_retry"], false);
    let mut evaluation_job = Value::Null;
    for _ in 0..200 {
        let response = send(
            &app,
            get_request("/api/training/jobs/evaluation-queue-test-001"),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        evaluation_job = json_body(response).await;
        if evaluation_job["status"] == "succeeded" || evaluation_job["status"] == "failed" {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    }
    assert_eq!(evaluation_job["status"], "succeeded", "{evaluation_job}");
    assert_eq!(evaluation_job["stage"], "completed");
    let evaluation_run = evaluation_job["result"].clone();
    let response = send(
        &app,
        json_request(
            "POST",
            &format!("/api/language/evaluation-sets/{evaluation_set_id}/queue"),
            &queued_eval_body.to_string(),
        ),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(json_body(response).await["idempotent_replay"], true);
    assert_eq!(evaluation_run["case_count"], 3);
    assert_eq!(evaluation_run["partition"], "test");
    assert_eq!(evaluation_run["test_set_consumed"], true);
    assert_eq!(
        evaluation_run["category_summary"].as_array().unwrap().len(),
        2
    );
    assert_eq!(evaluation_run["results"][1]["prior_turn_count"], 0);
    assert_eq!(evaluation_run["results"][2]["prior_turn_count"], 1);
    assert_eq!(
        evaluation_run["results"][2]["conversation_id"],
        "memory-smoke-1"
    );
    assert_eq!(
        evaluation_run["results"][0]["source_reference"],
        "authored://conversation-case-1"
    );
    let run_id = evaluation_run["run_id"].as_str().unwrap();
    let response = send(
        &app,
        json_request(
            "POST",
            &format!("/api/language/evaluation-sets/{evaluation_set_id}/run"),
            &run_body.to_string(),
        ),
    )
    .await;
    assert_eq!(response.status(), StatusCode::CONFLICT);
    let rating_body = json!({"case_index":0,"human_rating":4,"review_note":"Phản hồi có liên quan, cần xem độ chính xác."});
    let response = send(
        &app,
        json_request(
            "POST",
            &format!("/api/language/evaluation-runs/{run_id}/ratings"),
            &rating_body.to_string(),
        ),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);

    let response = send(&app, get_request("/api/language/experiments")).await;
    assert_eq!(response.status(), StatusCode::OK);
    let experiments = json_body(response).await;
    assert_eq!(experiments["count"], 4);
    assert_eq!(experiments["experiments"][0]["split_id"], split["split_id"]);
    assert_eq!(
        experiments["experiments"][0]["checkpoint_sha256"]
            .as_str()
            .unwrap()
            .len(),
        64
    );
    let run_ids = experiments["experiments"]
        .as_array()
        .unwrap()
        .iter()
        .map(|run| run["run_id"].as_str().unwrap())
        .collect::<Vec<_>>()
        .join(",");
    let response = send(
        &app,
        get_request(&format!(
            "/api/language/experiments/compare?run_ids={run_ids}"
        )),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(json_body(response).await["count"], 4);
    let response = send(&app, get_request("/api/language/evaluation-runs")).await;
    assert_eq!(response.status(), StatusCode::OK);
    let eval_runs = json_body(response).await;
    assert_eq!(eval_runs["runs"][0]["rated_cases"], 1);
    assert_eq!(eval_runs["runs"][0]["average_human_rating"], 4.0);

    let eval_as_train = json!({"dataset_id":evaluation_set_id,"epochs":1,"learning_rate":0.003,"d_model":8,"n_heads":2,"n_layers":1,"max_seq_len":48,"ff_hidden_size":16,"max_vocab":160,"seed":12});
    let response = send_transformer_training(
        &app,
        "/api/language/transformer/chat/train",
        &eval_as_train.to_string(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    let eval_cases_path = temp
        .path()
        .join("data/language/evaluation/sets")
        .join(evaluation_set_id)
        .join("cases.jsonl");
    let original_eval_cases = fs::read(&eval_cases_path).unwrap();
    fs::write(&eval_cases_path, "tampered\n").unwrap();
    let response = send(
        &app,
        json_request(
            "POST",
            &format!("/api/language/evaluation-sets/{evaluation_set_id}/run"),
            &run_body.to_string(),
        ),
    )
    .await;
    assert_eq!(response.status(), StatusCode::CONFLICT);
    fs::write(&eval_cases_path, original_eval_cases).unwrap();

    let normalized = temp
        .path()
        .join("data/language/instruction")
        .join(dataset_id)
        .join("records.jsonl");
    let original = fs::read(&normalized).unwrap();
    fs::write(&normalized, "tampered\n").unwrap();
    let response = send(
        &app,
        json_request(
            "POST",
            "/api/language/transformer/chat/train",
            &train_body.to_string(),
        ),
    )
    .await;
    assert_eq!(response.status(), StatusCode::CONFLICT);
    fs::write(&normalized, original).unwrap();
    worker_task.abort();
}

#[tokio::test]
async fn instruction_dataset_rejects_invalid_jsonl_and_wrong_extension() {
    let temp = tempfile::tempdir().unwrap();
    let app = build_router(demo_state(false).with_root(temp.path()));
    let wrong_extension = Request::builder()
        .method("POST")
        .uri("/api/language/datasets/upload?filename=dialogs.txt")
        .body(Body::from("not jsonl"))
        .unwrap();
    assert_eq!(
        send(&app, wrong_extension).await.status(),
        StatusCode::BAD_REQUEST
    );

    let invalid = Request::builder()
        .method("POST")
        .uri("/api/language/datasets/upload?filename=dialogs.jsonl")
        .body(Body::from("{bad json}\n"))
        .unwrap();
    assert_eq!(send(&app, invalid).await.status(), StatusCode::BAD_REQUEST);
    assert!(!temp.path().join("data/language/instruction").exists());
}

#[tokio::test]
async fn chat_conversations_and_explicit_memories_are_persisted_independently() {
    let temp = tempfile::tempdir().unwrap();
    let app = build_router(demo_state(false).with_root(temp.path()));

    let created = send(
        &app,
        json_request(
            "POST",
            "/api/language/conversations",
            r#"{"title":"Trao đổi về Rust"}"#,
        ),
    )
    .await;
    assert_eq!(created.status(), StatusCode::OK);
    let conversation = json_body(created).await;
    let id = conversation["conversation_id"].as_str().unwrap();
    assert!(id.starts_with("hana-chat-"));

    let listed = send(&app, get_request("/api/language/conversations")).await;
    assert_eq!(listed.status(), StatusCode::OK);
    let listed = json_body(listed).await;
    assert_eq!(listed["conversations"].as_array().unwrap().len(), 1);
    assert!(listed["conversations"][0].get("messages").is_none());

    let memory = send(
        &app,
        json_request(
            "POST",
            "/api/language/memories",
            r#"{"content":"Ưu tiên ví dụ Rust bằng tiếng Việt","category":"preference"}"#,
        ),
    )
    .await;
    assert_eq!(memory.status(), StatusCode::OK);
    let memory = json_body(memory).await;
    assert_eq!(memory["category"], "preference");

    let memories = send(&app, get_request("/api/language/memories")).await;
    assert_eq!(memories.status(), StatusCode::OK);
    assert_eq!(
        json_body(memories).await["memories"]
            .as_array()
            .unwrap()
            .len(),
        1
    );

    let detail = send(
        &app,
        get_request(&format!("/api/language/conversations/{id}")),
    )
    .await;
    assert_eq!(detail.status(), StatusCode::OK);
    assert_eq!(json_body(detail).await["summary"], "");

    let deleted = send(
        &app,
        Request::builder()
            .method("DELETE")
            .uri(format!("/api/language/conversations/{id}"))
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(deleted.status(), StatusCode::OK);
    assert!(!temp
        .path()
        .join("data/language/conversations")
        .join(format!("{id}.json"))
        .exists());
}

#[tokio::test]
async fn chat_without_instruction_checkpoint_uses_safe_deterministic_fallback() {
    let temp = tempfile::tempdir().unwrap();
    let app = build_router(demo_state(false).with_root(temp.path()));

    let created = send(
        &app,
        json_request(
            "POST",
            "/api/language/conversations",
            r#"{"title":"Kiểm tra checkpoint thiếu"}"#,
        ),
    )
    .await;
    assert_eq!(created.status(), StatusCode::OK);
    let conversation = json_body(created).await;
    let id = conversation["conversation_id"].as_str().unwrap();

    let response = send(
        &app,
        json_request(
            "POST",
            &format!("/api/language/conversations/{id}/messages"),
            r#"{"message":"Xin chào Hana"}"#,
        ),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);

    let checkpoint_dir = temp.path().join("models/language/chat");
    fs::create_dir_all(&checkpoint_dir).unwrap();
    fs::write(
        checkpoint_dir.join("broken-checkpoint.json"),
        b"{not valid json",
    )
    .unwrap();
    let malformed = send(
        &app,
        json_request(
            "POST",
            &format!("/api/language/conversations/{id}/messages"),
            r#"{"message":"Thử checkpoint lỗi","model_id":"broken-checkpoint"}"#,
        ),
    )
    .await;
    assert_eq!(malformed.status(), StatusCode::CONFLICT);

    let detail = send(
        &app,
        get_request(&format!("/api/language/conversations/{id}")),
    )
    .await;
    assert_eq!(detail.status(), StatusCode::OK);
    let messages = json_body(detail).await["messages"]
        .as_array()
        .unwrap()
        .clone();
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0]["role"], "user");
    assert_eq!(messages[0]["content"], "Xin chào Hana");
    assert_eq!(messages[1]["role"], "assistant");
}

async fn chat_done_json(response: Response) -> Value {
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response.headers().get("content-type").unwrap(),
        "text/event-stream"
    );
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let event = String::from_utf8(bytes.to_vec()).expect("chat event must be valid UTF-8");
    let data = event
        .lines()
        .find_map(|line| line.strip_prefix("data: "))
        .expect("chat response must contain a done event payload");
    serde_json::from_str(data).unwrap()
}

#[tokio::test]
async fn chat_fallback_clarifies_missing_information_and_accepts_follow_up_turn() {
    let temp = tempfile::tempdir().unwrap();
    let app = build_router(demo_state(false).with_root(temp.path()));
    let created = send(
        &app,
        json_request(
            "POST",
            "/api/language/conversations",
            r#"{"title":"Kiểm tra hỏi lại"}"#,
        ),
    )
    .await;
    let id = json_body(created).await["conversation_id"]
        .as_str()
        .unwrap()
        .to_string();
    let messages_url = format!("/api/language/conversations/{id}/messages");

    let first = send(
        &app,
        json_request("POST", &messages_url, r#"{"message":"Giải thích"}"#),
    )
    .await;
    let first = chat_done_json(first).await;
    assert_eq!(first["clarification_required"], true);
    assert_eq!(first["reply_kind"], "clarification");
    assert!(first["assistant_response"]
        .as_str()
        .unwrap()
        .contains("chủ đề nào"));

    // A concrete next turn is accepted after the clarification. With no SFT
    // checkpoint, the fallback reports its limitation instead of inventing an answer.
    let follow_up = send(
        &app,
        json_request(
            "POST",
            &messages_url,
            r#"{"message":"Giải thích cách hoạt động của Transformer"}"#,
        ),
    )
    .await;
    let follow_up = chat_done_json(follow_up).await;
    assert_eq!(follow_up["clarification_required"], false);
    assert_eq!(follow_up["reply_kind"], "instruction_model_unavailable");

    let ambiguous_follow_up = send(
        &app,
        json_request("POST", &messages_url, r#"{"message":"làm tiếp"}"#),
    )
    .await;
    let ambiguous_follow_up = chat_done_json(ambiguous_follow_up).await;
    assert_eq!(ambiguous_follow_up["clarification_required"], true);
    assert_eq!(ambiguous_follow_up["reply_kind"], "clarification");

    let detail = send(
        &app,
        get_request(&format!("/api/language/conversations/{id}")),
    )
    .await;
    let messages = json_body(detail).await["messages"]
        .as_array()
        .unwrap()
        .clone();
    assert_eq!(messages.len(), 6);
    assert_eq!(messages[0]["content"], "Giải thích");
    assert_eq!(messages[1]["kind"], "clarification");
    assert_eq!(
        messages[2]["content"],
        "Giải thích cách hoạt động của Transformer"
    );
    assert_eq!(messages[3]["kind"], "instruction_model_unavailable");
    assert_eq!(messages[4]["content"], "làm tiếp");
    assert_eq!(messages[5]["kind"], "clarification");
}

#[tokio::test]
async fn chat_fallback_preserves_vietnamese_utf8_in_response_and_conversation_history() {
    let temp = tempfile::tempdir().unwrap();
    let app = build_router(demo_state(false).with_root(temp.path()));
    let created = send(
        &app,
        json_request(
            "POST",
            "/api/language/conversations",
            r#"{"title":"Kiểm tra Unicode"}"#,
        ),
    )
    .await;
    let id = json_body(created).await["conversation_id"]
        .as_str()
        .unwrap()
        .to_string();
    let message = "Xin chào Hana — tôi cần trợ giúp về cấu trúc dữ liệu và giải thuật.";
    let response = send(
        &app,
        json_request(
            "POST",
            &format!("/api/language/conversations/{id}/messages"),
            &json!({"message": message}).to_string(),
        ),
    )
    .await;
    let response = chat_done_json(response).await;
    assert_eq!(response["reply_kind"], "greeting");
    let answer = response["assistant_response"].as_str().unwrap();
    assert!(answer.contains("Chào bạn"));
    assert!(answer.contains("trợ lý AI"));
    assert!(!answer.contains('\u{fffd}'));
    assert!(!answer.contains("Ã¡"));

    let detail = send(
        &app,
        get_request(&format!("/api/language/conversations/{id}")),
    )
    .await;
    let messages = json_body(detail).await["messages"]
        .as_array()
        .unwrap()
        .clone();
    assert_eq!(messages[0]["content"], message);
    assert_eq!(messages[1]["content"], answer);
    assert!(messages.iter().all(|item| {
        item["content"]
            .as_str()
            .is_some_and(|content| !content.contains('\u{fffd}') && !content.contains("Ã¡"))
    }));
}

#[tokio::test]
async fn chat_fallback_recalls_explicit_user_fact_across_multiple_turns() {
    let temp = tempfile::tempdir().unwrap();
    let app = build_router(demo_state(false).with_root(temp.path()));
    let created = send(
        &app,
        json_request(
            "POST",
            "/api/language/conversations",
            r#"{"title":"Ngữ cảnh nhiều lượt"}"#,
        ),
    )
    .await;
    let id = json_body(created).await["conversation_id"]
        .as_str()
        .unwrap()
        .to_string();
    let messages_url = format!("/api/language/conversations/{id}/messages");

    let first = send(
        &app,
        json_request("POST", &messages_url, r#"{"message":"Tôi tên An."}"#),
    )
    .await;
    let first = chat_done_json(first).await;
    assert_eq!(first["reply_kind"], "instruction_model_unavailable");

    let second = send(
        &app,
        json_request("POST", &messages_url, r#"{"message":"Tôi tên gì?"}"#),
    )
    .await;
    let second = chat_done_json(second).await;
    assert_eq!(second["reply_kind"], "contextual_memory");
    assert_eq!(
        second["assistant_response"],
        "Bạn đã giới thiệu tên là An trong cuộc trò chuyện này."
    );
    assert_eq!(second["model_generated"], false);
}

#[tokio::test]
async fn external_worker_recovers_stale_running_job_and_shuts_down_gracefully() {
    let temp = tempfile::tempdir().unwrap();
    let jobs_dir = temp.path().join("data/training/jobs");
    fs::create_dir_all(&jobs_dir).unwrap();
    let training_dir = temp.path().join("data/training");
    fs::write(training_dir.join("worker.lock"), "stale-pid").unwrap();
    fs::write(training_dir.join("worker.heartbeat"), "1").unwrap();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let stale_job_path = jobs_dir.join("stale-worker-job-001.json");
    fs::write(
        &stale_job_path,
        serde_json::to_vec(&json!({
            "request_id": "stale-worker-job-001",
            "job_type": "instruction_sft_resume",
            "status": "running",
            "stage": "training",
            "attempt_count": 1,
            "updated_at": now,
            "automatic_retry": false
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(stale_job_path.with_extension("heartbeat"), now.to_string()).unwrap();

    let worker_state = demo_state(false).with_root(temp.path());
    let worker_task = tokio::spawn(async move { hana_api::run_worker_service(worker_state).await });
    let mut recovered = Value::Null;
    for _ in 0..100 {
        recovered = serde_json::from_slice(&fs::read(&stale_job_path).unwrap()).unwrap();
        if recovered["status"] == "failed" {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    assert_eq!(recovered["status"], "failed");
    assert_eq!(recovered["stage"], "worker_restart_recovery");
    assert_eq!(recovered["automatic_retry"], false);
    assert!(temp.path().join("data/training/worker.heartbeat").is_file());
    let app = build_router(demo_state(false).with_root(temp.path()));
    let status = send(&app, get_request("/api/training/status")).await;
    assert_eq!(json_body(status).await["worker"]["online"], true);

    fs::write(temp.path().join("data/training/shutdown.request"), "stop").unwrap();
    let result = tokio::time::timeout(std::time::Duration::from_secs(3), worker_task)
        .await
        .expect("worker should stop after the graceful shutdown request")
        .expect("worker task should join");
    result.expect("worker service should exit cleanly");
    assert!(!temp.path().join("data/training/worker.lock").exists());
    assert!(!temp.path().join("data/training/worker.heartbeat").exists());
    let status = send(&app, get_request("/api/training/status")).await;
    assert_eq!(json_body(status).await["worker"]["online"], false);
}

#[tokio::test]
async fn conversation_pipeline_readiness_reports_corpus_blockers_without_training() {
    let temp = tempfile::tempdir().unwrap();
    let corpus_id = "hana-corpus-readiness-fixture";
    let corpus_dir = temp.path().join("data/language/corpus").join(corpus_id);
    fs::create_dir_all(&corpus_dir).unwrap();
    let source = b"fixture corpus source\n";
    fs::write(corpus_dir.join("source.jsonl"), source).unwrap();
    let manifest = json!({
        "corpus_id": corpus_id,
        "source_sha256": format!("{:x}", Sha256::digest(source)),
        "created_at": 123,
        "records": [{
            "sample_id": "fixture-pending-001",
            "review": {
                "status": "pending",
                "license_evidence_url": null,
                "factuality_checked": false,
                "safety_checked": false
            },
            "source_license_verified": false,
            "privacy_checked": false,
            "split_group": "fixture-group",
            "task_type": "pretraining_text",
            "text": "Nội dung fixture chỉ dùng để kiểm tra trạng thái pipeline."
        }]
    });
    fs::write(
        corpus_dir.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let app = build_router(demo_state(false).with_root(temp.path()));
    let response = send(&app, get_request("/api/language")).await;
    assert_eq!(response.status(), StatusCode::OK);
    let status = json_body(response).await;
    let pipeline = &status["conversation_pipeline"];
    assert_eq!(pipeline["chat_ready"], false);
    assert_eq!(
        pipeline["generation_backend"],
        "hana_native_transformer_checkpoint"
    );
    assert_eq!(pipeline["trained_from_scratch"], true);
    assert_eq!(pipeline["external_llm_provider"], false);
    assert_eq!(status["ollama_required"], false);
    assert_eq!(status["model_origin"], "hana_random_initialization");
    assert_eq!(status["model_type"], "hana_native_language_model_suite");
    assert_eq!(
        status["primary_chat_model_type"],
        "hana_decoder_only_transformer"
    );
    assert_eq!(pipeline["latest_transformer_available"], false);
    assert_eq!(pipeline["latest_transformer_provenance_valid"], false);
    assert_eq!(pipeline["latest_transformer_eligible_for_sft"], false);
    assert_eq!(pipeline["latest_instruction_available"], false);
    assert_eq!(pipeline["corpora"][0]["corpus_id"], corpus_id);
    assert_eq!(pipeline["corpora"][0]["integrity_verified"], true);
    assert_eq!(pipeline["corpora"][0]["record_count"], 1);
    assert_eq!(pipeline["corpora"][0]["approved_count"], 0);
    assert_eq!(pipeline["corpora"][0]["pending_count"], 1);
    assert_eq!(pipeline["corpora"][0]["license_unverified_count"], 1);
    assert_eq!(pipeline["corpora"][0]["pretraining_split_complete"], false);
    assert!(!temp.path().join("models/language/chat").exists());
}

#[tokio::test]
async fn provenance_corpus_upload_validates_draft_2020_12_and_keeps_source_immutable() {
    let temp = tempfile::tempdir().unwrap();
    let app = reviewer_app(temp.path());
    let evidence_quote = "Ownership quản lý quyền sở hữu giá trị trong Rust.";
    let evidence_hash = format!("{:x}", Sha256::digest(evidence_quote.as_bytes()));
    let record = json!({
        "sample_id":"vi-tech-001", "language":"vi", "domain":"technology",
        "task_type":"explanation", "difficulty":"basic", "tags":["rust"],
        "source":{"title":"Rust Book","publisher":"Rust Project","url":"https://doc.rust-lang.org/book/",
            "license":"CC-BY-4.0","license_url":"https://creativecommons.org/licenses/by/4.0/",
            "accessed_at":"2026-12-26","content_sha256":"a".repeat(64)},
        "review":{"status":"pending","reviewer":"reviewer-1","reviewed_at":null,
            "factuality_checked":true,"safety_checked":true},
        "privacy_checked":true,"split_group":"rust-book-ch1",
        "instruction":"Giải thích Rust ownership","input":evidence_quote,"response":evidence_quote,
        "evidence":{"quote":evidence_quote,"start_char":0,"end_char":evidence_quote.chars().count(),"source_text_sha256":evidence_hash}
    });
    let body = format!("{}\n", record);
    let upload = Request::builder()
        .method("POST")
        .uri("/api/language/corpus?filename=rust.jsonl")
        .header("content-type", "application/x-ndjson")
        .body(Body::from(body.clone()))
        .unwrap();
    let response = send(&app, upload).await;
    let response_status = response.status();
    let created = json_body(response).await;
    assert_eq!(response_status, StatusCode::OK, "upload error: {created}");
    assert_eq!(created["record_count"], 1);
    assert_eq!(created["status"], "pending_review");
    let corpus_id = created["corpus_id"].as_str().unwrap();
    let source_path = temp
        .path()
        .join("data/language/corpus")
        .join(corpus_id)
        .join("source.jsonl");
    let original = fs::read(&source_path).unwrap();
    assert_eq!(original, body.as_bytes());

    let export = send(
        &app,
        json_request(
            "POST",
            &format!("/api/language/corpus/{corpus_id}/export"),
            "{\"seed\":42}",
        ),
    )
    .await;
    assert_eq!(export.status(), StatusCode::CONFLICT);
    let review_without_evidence = json!({"sample_id":"vi-tech-001","status":"approved","reviewer":"teacher","notes":"checked","source_license_verified":true,"privacy_checked":true,"factuality_checked":true,"safety_checked":true}).to_string();
    let review = json!({"sample_id":"vi-tech-001","status":"approved","reviewer":"teacher","notes":"checked","source_license_verified":true,"license_evidence_url":"https://example.org/license","privacy_checked":true,"factuality_checked":true,"safety_checked":true}).to_string();
    let incomplete_review =
        json!({"sample_id":"vi-tech-001","status":"approved","reviewer":"teacher"}).to_string();
    let missing_reviewer_auth = send(
        &app,
        json_request(
            "POST",
            &format!("/api/language/corpus/{corpus_id}/review"),
            &incomplete_review,
        ),
    )
    .await;
    assert_eq!(missing_reviewer_auth.status(), StatusCode::FORBIDDEN);
    let incomplete = send_reviewer(
        &app,
        &format!("/api/language/corpus/{corpus_id}/review"),
        &incomplete_review,
    )
    .await;
    assert_eq!(incomplete.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let missing_evidence = send_reviewer(
        &app,
        &format!("/api/language/corpus/{corpus_id}/review"),
        &review_without_evidence,
    )
    .await;
    assert_eq!(missing_evidence.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let response = send_reviewer(
        &app,
        &format!("/api/language/corpus/{corpus_id}/review"),
        &review,
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(fs::read(&source_path).unwrap(), original);

    let export = send(
        &app,
        json_request(
            "POST",
            &format!("/api/language/corpus/{corpus_id}/export"),
            "{\"seed\":42}",
        ),
    )
    .await;
    assert_eq!(export.status(), StatusCode::OK);
    let exported = json_body(export).await;
    assert_eq!(exported["export"]["total_examples"], 1);
    let export_path = PathBuf::from(exported["path"].as_str().unwrap());
    assert!(export_path.join("train.jsonl").is_file());
    assert!(export_path.join("validation.jsonl").is_file());
    assert!(export_path.join("test.jsonl").is_file());
    assert!(export_path.join("sidecar.jsonl").is_file());
    let sidecar = fs::read_to_string(export_path.join("sidecar.jsonl")).unwrap();
    assert!(sidecar.contains("https://example.org/license"));

    let detail = send(
        &app,
        get_request(&format!("/api/language/corpus/{corpus_id}")),
    )
    .await;
    assert_eq!(detail.status(), StatusCode::OK);
    let detail = json_body(detail).await;
    assert_eq!(detail["records"][0]["sample_id"], "vi-tech-001");
    assert_eq!(
        detail["records"][0]["review"]["license_evidence_url"],
        "https://example.org/license"
    );
    assert_eq!(detail["review_events"].as_array().unwrap().len(), 1);

    assert_eq!(detail["review_events"][0]["sample_id"], "vi-tech-001");
    assert_eq!(detail["review_events"][0]["status"], "approved");
    assert_eq!(
        detail["review_events"][0]["reviewer"],
        "integration-test-reviewer"
    );
    assert_eq!(detail["review_events"][0]["notes"], "checked");
    assert_eq!(detail["review_events"][0]["source_license_verified"], true);
    assert_eq!(detail["review_events"][0]["privacy_checked"], true);
    assert_eq!(detail["review_events"][0]["factuality_checked"], true);
    assert_eq!(detail["review_events"][0]["safety_checked"], true);
    assert_eq!(
        detail["review_events"][0]["license_evidence_url"],
        "https://example.org/license"
    );
    let quality = send(
        &app,
        get_request(&format!("/api/language/corpus/{corpus_id}/quality")),
    )
    .await;
    assert_eq!(quality.status(), StatusCode::OK);
    let quality = json_body(quality).await;
    assert_eq!(quality["domain_counts"]["technology"], 1);
    assert_eq!(quality["source_counts"]["Rust Project"], 1);
    assert_eq!(quality["license_counts"]["CC-BY-4.0"], 1);
    assert_eq!(quality["review_status_counts"]["approved"], 1);
    assert_eq!(quality["license_verified_count"], 1);
    assert_eq!(quality["license_evidence_missing_count"], 0);
    assert_eq!(quality["split"]["seed"], 42);
    assert_eq!(quality["split"]["distinct_groups"], 1);
    assert_eq!(quality["split"]["leakage_group_count"], 0);
    assert_eq!(quality["export_readiness"]["ready"], false);
    assert!(quality["pii_heuristic_note"]
        .as_str()
        .unwrap()
        .contains("do not prove"));

    let invalid = json!({"sample_id":"x","language":"vi"}).to_string();
    let response = send(
        &app,
        Request::builder()
            .method("POST")
            .uri("/api/language/corpus?filename=invalid.jsonl")
            .header("content-type", "application/x-ndjson")
            .body(Body::from(invalid))
            .unwrap(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
    // The corpus root also contains the separate `exports` directory; count
    // corpus manifests rather than every directory entry.
    assert_eq!(
        fs::read_dir(temp.path().join("data/language/corpus"))
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| entry.path().join("manifest.json").is_file())
            .count(),
        1
    );
}

#[tokio::test]
async fn loopback_reviewer_can_record_a_local_decision_without_token_but_not_claim_verified_identity(
) {
    let temp = tempfile::tempdir().unwrap();
    let app = build_router(demo_state(false).with_root(temp.path()));
    let quote = "Ownership quản lý quyền sở hữu giá trị trong Rust.";
    let hash = format!("{:x}", Sha256::digest(quote.as_bytes()));
    let record = json!({
        "sample_id":"local-review-001", "language":"vi", "domain":"technology",
        "task_type":"explanation", "difficulty":"basic", "tags":["rust"],
        "source":{"title":"Rust Book","publisher":"Rust Project","url":"https://doc.rust-lang.org/book/",
            "license":"CC-BY-4.0","license_url":"https://creativecommons.org/licenses/by/4.0/",
            "accessed_at":"2026-12-26","content_sha256":"a".repeat(64)},
        "review":{"status":"pending","reviewer":"pending-human-review","reviewed_at":null,"factuality_checked":true,"safety_checked":true},
        "privacy_checked":true,"split_group":"rust-book-local",
        "instruction":"Giải thích Rust ownership","input":quote,"response":quote,
        "evidence":{"quote":quote,"start_char":0,"end_char":quote.chars().count(),"source_text_sha256":hash}
    });
    let upload = Request::builder()
        .method("POST")
        .uri("/api/language/corpus?filename=local-review.jsonl")
        .header("content-type", "application/x-ndjson")
        .body(Body::from(format!("{}\n", record)))
        .unwrap();
    let upload_response = send(&app, upload).await;
    let upload_status = upload_response.status();
    let created = json_body(upload_response).await;
    assert_eq!(
        upload_status,
        StatusCode::OK,
        "local reviewer test corpus upload failed: {created}"
    );
    let corpus_id = created["corpus_id"].as_str().unwrap();

    let mut request = json_request(
        "POST",
        &format!("/api/language/corpus/{corpus_id}/review"),
        &json!({"sample_id":"local-review-001","status":"approved","notes":"Local approval is not a verified production identity.","license_evidence_url":"https://creativecommons.org/licenses/by/4.0/","source_license_verified":true,"privacy_checked":true,"factuality_checked":true,"safety_checked":true}).to_string(),
    );
    request.extensions_mut().insert(ConnectInfo(
        "127.0.0.1:54321".parse::<std::net::SocketAddr>().unwrap(),
    ));
    let response = send(&app, request).await;
    assert_eq!(response.status(), StatusCode::OK);

    let detail = json_body(
        send(
            &app,
            get_request(&format!("/api/language/corpus/{corpus_id}")),
        )
        .await,
    )
    .await;
    let review = &detail["records"][0]["review"];
    assert_eq!(review["status"], "approved");
    assert!(review["reviewer"]
        .as_str()
        .unwrap()
        .starts_with("local-session:"));
    assert_eq!(review["identity_verified"], false);
    assert!(review["authenticated_reviewer_id"].is_null());
    assert_eq!(detail["review_events"].as_array().unwrap().len(), 1);

    let export = send(
        &app,
        json_request(
            "POST",
            &format!("/api/language/corpus/{corpus_id}/export"),
            "{\"seed\":42}",
        ),
    )
    .await;
    assert_eq!(export.status(), StatusCode::OK);
    let export_result = json_body(export).await;
    assert_eq!(
        export_result["export"]["export_mode"],
        "local_development_unverified_reviewer"
    );
    assert_eq!(
        export_result["export"]["reviewer_identity_gate"],
        "disabled_for_local_training_only"
    );

    let mut remote_request = json_request(
        "POST",
        &format!("/api/language/corpus/{corpus_id}/review"),
        &json!({"sample_id":"local-review-001","status":"pending","notes":"Remote without reviewer credential must be denied."}).to_string(),
    );
    remote_request.extensions_mut().insert(ConnectInfo(
        "192.0.2.10:54321".parse::<std::net::SocketAddr>().unwrap(),
    ));
    let remote_response = send(&app, remote_request).await;
    assert_eq!(remote_response.status(), StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn dialogue_records_without_source_span_evidence_cannot_be_approved_or_exported() {
    let temp = tempfile::tempdir().unwrap();
    let app = reviewer_app(temp.path());
    let make_record = |sample_id: &str, topic: &str| {
        json!({
            "sample_id":sample_id, "language":"vi", "domain":"technology",
            "task_type":"multi_turn_dialogue", "difficulty":"basic", "tags":["dialogue"],
            "source":{"title":"Hana documentation","publisher":"Hana project","url":"https://example.org/hana",
                "license":"CC-BY-4.0","license_url":"https://creativecommons.org/licenses/by/4.0/",
                "accessed_at":"2026-12-26","content_sha256":"b".repeat(64)},
            "review":{"status":"pending","reviewer":"reviewer-1","reviewed_at":null,
                "factuality_checked":true,"safety_checked":true},
            "privacy_checked":true,"split_group":"same-origin-section",
            "messages":[
                {"role":"user","content":format!("Giải thích {topic} là gì?")},
                {"role":"assistant","content":format!("{topic} là một khái niệm kỹ thuật.")},
                {"role":"user","content":format!("Cho ví dụ về {topic}.")},
                {"role":"assistant","content":format!("Ví dụ minh họa cho {topic}.")}
            ]
        })
    };
    let records = [
        make_record("vi-dialogue-001", "Rust ownership"),
        make_record("vi-dialogue-002", "Rust borrowing"),
    ];
    let body = records
        .iter()
        .map(Value::to_string)
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    let upload = Request::builder()
        .method("POST")
        .uri("/api/language/corpus?filename=dialogues.jsonl")
        .header("content-type", "application/x-ndjson")
        .body(Body::from(body))
        .unwrap();
    let response = send(&app, upload).await;
    assert_eq!(response.status(), StatusCode::OK);
    let corpus_id = json_body(response).await["corpus_id"]
        .as_str()
        .unwrap()
        .to_owned();

    for sample_id in ["vi-dialogue-001", "vi-dialogue-002"] {
        let review = json!({"sample_id":sample_id,"status":"approved","reviewer":"teacher","source_license_verified":true,"license_evidence_url":"https://example.org/license","privacy_checked":true,"factuality_checked":true,"safety_checked":true});
        let response = send_reviewer(
            &app,
            &format!("/api/language/corpus/{corpus_id}/review"),
            &review.to_string(),
        )
        .await;
        assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
    }

    let detail = send(
        &app,
        get_request(&format!("/api/language/corpus/{corpus_id}")),
    )
    .await;
    assert_eq!(detail.status(), StatusCode::OK);
    let detail = json_body(detail).await;
    assert!(detail["records"]
        .as_array()
        .unwrap()
        .iter()
        .all(|record| record["review"]["status"] == "pending"));

    let response = send(
        &app,
        json_request(
            "POST",
            &format!("/api/language/corpus/{corpus_id}/export"),
            "{\"seed\":42}",
        ),
    )
    .await;
    assert_eq!(response.status(), StatusCode::CONFLICT);
}

#[tokio::test]
async fn approved_corpus_export_trains_pretraining_then_sft_without_using_test_for_updates() {
    let temp = tempfile::tempdir().unwrap();
    let app = reviewer_app(temp.path());
    let mut groups: [Vec<String>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for index in 0..10_000usize {
        let group = format!("approved-source-group-{index}");
        let digest = format!("{:x}", Sha256::digest(format!("42:{group}").as_bytes()));
        let bucket = u32::from_str_radix(&digest[..8], 16).unwrap() % 100;
        let split_index = if bucket < 80 {
            0
        } else if bucket < 90 {
            1
        } else {
            2
        };
        if groups[split_index].len() < 3 {
            groups[split_index].push(group);
        }
        if groups.iter().all(|values| values.len() == 3) {
            break;
        }
    }
    assert!(groups.iter().all(|values| values.len() == 3));

    let mut records = Vec::new();
    for (split_index, split_groups) in groups.iter().enumerate() {
        for (group_index, group) in split_groups.iter().enumerate() {
            let sequence = split_index * 3 + group_index;
            let common = json!({
                "language":"vi", "domain":"education", "difficulty":"basic",
                "tags":["integration-test"],
                "source":{"title":format!("Test document {sequence}"),"publisher":"Hana test fixture",
                    "url":format!("https://example.org/open/{sequence}"),"license":"CC-BY-4.0",
                    "license_url":"https://creativecommons.org/licenses/by/4.0/","accessed_at":"2026-12-27",
                    "content_sha256":"c".repeat(64)},
                "review":{"status":"pending","reviewer":"pending","reviewed_at":null,
                    "factuality_checked":true,"safety_checked":true},
                "privacy_checked":true,"split_group":group
            });
            let mut text_record = common.clone();
            text_record["sample_id"] = json!(format!("vi-test-text-{sequence:02}"));
            text_record["task_type"] = json!("pretraining_text");
            text_record["text"] = json!(format!(
                "Tài liệu tiếng Việt số {sequence} trình bày kiến thức nền tảng về giáo dục, phương pháp học tập, tư duy phản biện và cách kiểm chứng thông tin. Nội dung này được dùng để kiểm tra pipeline tiền huấn luyện từ các tài liệu có nguồn."
            ));
            records.push(text_record);

            let mut sft_record = common;
            sft_record["sample_id"] = json!(format!("vi-test-sft-{sequence:02}"));
            sft_record["task_type"] = json!("explanation");
            sft_record["instruction"] = json!(format!("Giải thích chủ đề học tập số {sequence}"));
            let grounded_response = format!(
                "Chủ đề {sequence} cần được giải thích bằng khái niệm rõ ràng, ví dụ phù hợp và nguồn có thể kiểm tra."
            );
            let evidence_hash = format!("{:x}", Sha256::digest(grounded_response.as_bytes()));
            sft_record["source"]["content_sha256"] = json!(evidence_hash);
            sft_record["input"] = json!(grounded_response);
            sft_record["response"] = json!(grounded_response);
            sft_record["evidence"] = json!({
                "quote":grounded_response,
                "start_char":0,
                "end_char":grounded_response.chars().count(),
                "source_text_sha256":evidence_hash
            });
            records.push(sft_record);
        }
    }
    let body = records
        .iter()
        .map(Value::to_string)
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    let uploaded = send(
        &app,
        Request::builder()
            .method("POST")
            .uri("/api/language/corpus?filename=approved-training-fixture.jsonl")
            .header("content-type", "application/x-ndjson")
            .body(Body::from(body))
            .unwrap(),
    )
    .await;
    assert_eq!(uploaded.status(), StatusCode::OK);
    let corpus_id = json_body(uploaded).await["corpus_id"]
        .as_str()
        .unwrap()
        .to_string();

    for record in &records {
        let review = json!({
            "sample_id":record["sample_id"],"status":"approved","reviewer":"integration-test",
            "notes":"Fixture has verified open license, no PII and reviewed content.",
            "source_license_verified":true,"license_evidence_url":"https://example.org/license",
            "privacy_checked":true,"factuality_checked":true,"safety_checked":true
        });
        let response = send_reviewer(
            &app,
            &format!("/api/language/corpus/{corpus_id}/review"),
            &review.to_string(),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
    }

    let export_response = send(
        &app,
        json_request(
            "POST",
            &format!("/api/language/corpus/{corpus_id}/export"),
            "{\"seed\":42}",
        ),
    )
    .await;
    assert_eq!(export_response.status(), StatusCode::OK);
    let export = json_body(export_response).await["export"].clone();
    assert_eq!(export["pretraining_counts"]["train"], 3);
    assert_eq!(export["pretraining_counts"]["validation"], 3);
    assert_eq!(export["pretraining_counts"]["test"], 3);
    assert_eq!(export["counts"]["train"], 3);
    assert_eq!(export["counts"]["validation"], 3);
    assert_eq!(export["counts"]["test"], 3);

    // Automatic SFT must not silently skip pretraining. The explicit manual
    // scratch experiment remains available but is not part of auto mode.
    let auto_scratch_sft_body = json!({
        "export_id":export["export_id"],"auto":true,"epochs":1,"learning_rate":0.001,
        "d_model":8,"n_heads":2,"n_layers":1,"max_seq_len":32,
        "ff_hidden_size":16,"max_vocab":256,"seed":43
    });
    // This request is expected to return an immediate 409 because automatic
    // SFT must not skip pretraining. Do not use the retry helper, which treats
    // every 409 as a transient busy response.
    let auto_scratch_sft = send(
        &app,
        json_request(
            "POST",
            "/api/language/transformer/chat/train-from-export",
            &auto_scratch_sft_body.to_string(),
        ),
    )
    .await;
    assert_eq!(auto_scratch_sft.status(), StatusCode::CONFLICT);

    let scratch_sft_body = json!({
        "export_id":export["export_id"],"auto":false,"epochs":1,"learning_rate":0.001,
        "d_model":8,"n_heads":2,"n_layers":1,"max_seq_len":32,
        "ff_hidden_size":16,"max_vocab":256,"seed":43
    });
    let scratch_sft = send_transformer_training(
        &app,
        "/api/language/transformer/chat/train-from-export",
        &scratch_sft_body.to_string(),
    )
    .await;
    let scratch_sft_status = scratch_sft.status();
    let scratch_sft = json_body(scratch_sft).await;
    assert_eq!(
        scratch_sft_status,
        StatusCode::OK,
        "scratch SFT response: {scratch_sft}"
    );
    assert_eq!(scratch_sft["initialized_from_pretrained"], false);
    assert_eq!(scratch_sft["trained_from_scratch"], true);
    assert_eq!(scratch_sft["pretraining_skipped"], true);
    assert_eq!(
        scratch_sft["training_provenance"]["pipeline"],
        "local_corpus_export_sft_from_scratch_v1"
    );
    assert_eq!(
        scratch_sft["test_evaluation"]["used_for_gradient_updates"],
        false
    );
    assert!(PathBuf::from(scratch_sft["checkpoint"].as_str().unwrap()).is_file());
    let candidate_preview = send_transformer_training(
        &app,
        &format!(
            "/api/language/transformer/chat/candidates/{}/generate",
            scratch_sft["model_id"].as_str().unwrap()
        ),
        &json!({"message":"Chào Hana","max_new_tokens":4,"temperature":0.7,"seed":7}).to_string(),
    )
    .await;
    let candidate_preview_status = candidate_preview.status();
    let candidate_preview = json_body(candidate_preview).await;
    assert_eq!(
        candidate_preview_status,
        StatusCode::OK,
        "candidate preview: {candidate_preview}"
    );
    assert_eq!(
        candidate_preview["generation_mode"],
        "local_candidate_preview"
    );
    assert_eq!(candidate_preview["chat_ready"], false);
    assert_eq!(candidate_preview["production_promoted"], false);

    let candidate_connect = send_transformer_training(
        &app,
        &format!(
            "/api/language/transformer/chat/candidates/{}/connect",
            scratch_sft["model_id"].as_str().unwrap()
        ),
        "{}",
    )
    .await;
    let candidate_connect_status = candidate_connect.status();
    let candidate_connect = json_body(candidate_connect).await;
    assert_eq!(
        candidate_connect_status,
        StatusCode::OK,
        "candidate connection: {candidate_connect}"
    );
    assert_eq!(candidate_connect["connected"], true);
    assert_eq!(candidate_connect["production_promoted"], false);
    assert_eq!(candidate_connect["pretraining_skipped"], true);
    assert!(candidate_connect["quality_warning"]
        .as_str()
        .unwrap()
        .contains("huấn luyện từ đầu"));

    let pretrain_body = json!({
        "export_id":export["export_id"],"auto":true,"epochs":1,"learning_rate":0.001,
        "d_model":4,"n_heads":1,"n_layers":1,"max_seq_len":16,
        "ff_hidden_size":8,"max_vocab":256,"seed":42
    });
    let pretrain = send_transformer_training(
        &app,
        "/api/language/transformer/train",
        &pretrain_body.to_string(),
    )
    .await;
    let pretrain_status = pretrain.status();
    let pretrain = json_body(pretrain).await;
    assert_eq!(
        pretrain_status,
        StatusCode::OK,
        "pretraining response: {pretrain}"
    );
    assert_eq!(pretrain["trained_from_scratch"], true);
    assert_eq!(pretrain["auto_config"]["enabled"], true);
    assert_eq!(pretrain["auto_config"]["workload"], "language_transformer");
    assert_eq!(pretrain["auto_config"]["selected"]["d_model"], 4);
    assert!(pretrain["auto_config"]["overrides"]
        .as_array()
        .unwrap()
        .contains(&json!("d_model")));
    assert_eq!(
        pretrain["training_provenance"]["export_id"],
        export["export_id"]
    );
    assert_eq!(pretrain["test_evaluation"]["partition"], "test");
    assert_eq!(
        pretrain["test_evaluation"]["used_for_gradient_updates"],
        false
    );
    assert!(pretrain["test_evaluation"]["loss"]
        .as_f64()
        .unwrap()
        .is_finite());
    let checkpoint_path = PathBuf::from(pretrain["checkpoint"].as_str().unwrap());
    assert!(checkpoint_path.is_file());
    assert!(checkpoint_path.starts_with(temp.path().join("models/language/transformer")));

    let sft_body =
        json!({"export_id":export["export_id"],"base_model_id":pretrain["model_id"],"auto":true});
    let sft = send_transformer_training(
        &app,
        "/api/language/transformer/chat/train-from-export",
        &sft_body.to_string(),
    )
    .await;
    let sft_status = sft.status();
    let sft = json_body(sft).await;
    assert_eq!(sft_status, StatusCode::OK, "SFT response: {sft}");
    assert_eq!(sft["initialized_from_pretrained"], true);
    assert_eq!(sft["trained_from_scratch"], false);
    assert_eq!(sft["base_model_id"], pretrain["model_id"]);
    assert_eq!(sft["test_evaluation"]["partition"], "test");
    assert_eq!(sft["test_evaluation"]["used_for_gradient_updates"], false);
    assert_eq!(sft["promotion_status"], "candidate_pending_approval");
    assert_eq!(sft["auto_config"]["enabled"], true);
    assert_eq!(sft["auto_config"]["workload"], "instruction_sft_export");
    assert!(sft["auto_config"]["selected"]["epochs"].as_u64().unwrap() >= 2);
    assert!(PathBuf::from(sft["checkpoint"].as_str().unwrap()).is_file());

    let language_status = send(&app, get_request("/api/language")).await;
    assert_eq!(language_status.status(), StatusCode::OK);
    let language_status = json_body(language_status).await;
    assert_eq!(
        language_status["conversation_pipeline"]["latest_instruction_available"],
        false
    );
    let candidate_generation = send(
        &app,
        json_request(
            "POST",
            "/api/language/transformer/chat/generate",
            &json!({"model_id":sft["model_id"],"message":"Chào Hana","max_new_tokens":4,"temperature":0.7,"seed":7}).to_string(),
        ),
    ).await;
    assert_eq!(candidate_generation.status(), StatusCode::CONFLICT);
    let benchmark_knowledge = json!({
        "title":"Hana benchmark reference",
        "publisher":"Hana integration fixture",
        "source_url":"https://example.org/benchmark-hana",
        "license":"CC-BY-4.0",
        "license_url":"https://creativecommons.org/licenses/by/4.0/",
        "content":"Hana là trợ lý tiếng Việt được xây dựng trong dự án Hana AI Platform."
    });
    let knowledge_response = send(
        &app,
        json_request(
            "POST",
            "/api/language/knowledge",
            &benchmark_knowledge.to_string(),
        ),
    )
    .await;
    assert_eq!(knowledge_response.status(), StatusCode::OK);
    let knowledge = json_body(knowledge_response).await;
    let knowledge_review = send(
        &app,
        json_request(
            "POST",
            &format!(
                "/api/language/knowledge/{}/review",
                knowledge["document_id"].as_str().unwrap()
            ),
            &json!({"approved":true,"reviewer":"integration-test-reviewer"}).to_string(),
        ),
    )
    .await;
    assert_eq!(knowledge_review.status(), StatusCode::OK);
    let benchmark_categories = [
        "conversation",
        "general_knowledge",
        "reasoning",
        "coding",
        "rag_citations",
        "multi_turn_memory",
    ];
    let benchmark_cases = benchmark_categories
        .iter()
        .enumerate()
        .map(|(index, category)| {
            json!({
                "category": category,
                "instruction": if *category == "rag_citations" { "Dựa trên tài liệu, Hana là gì?".to_string() } else { format!("Câu hỏi đánh giá {category} số {index}") },
                "input": if *category == "multi_turn_memory" { "Lịch sử: người dùng đã nói tên trợ lý là Hana." } else { "" },
                "expected_response": format!("Đáp án tham chiếu {index}"),
                "source_reference": format!("authored://release-benchmark/{index}"),
                "scoring_rubric": "Người đánh giá kiểm tra tính đúng, đủ, rõ ràng và phù hợp ngữ cảnh.",
                "expected_source_urls": if *category == "rag_citations" { vec!["https://example.org/benchmark-hana".to_string()] } else { Vec::<String>::new() },
                "require_citation": *category == "rag_citations"
            })
        })
        .collect::<Vec<_>>();
    let benchmark_set = send(
        &app,
        json_request(
            "POST",
            "/api/language/evaluation-sets",
            &json!({"name":"Six-domain release benchmark fixture","partition":"test","cases":benchmark_cases}).to_string(),
        ),
    )
    .await;
    assert_eq!(benchmark_set.status(), StatusCode::OK);
    let benchmark_set = json_body(benchmark_set).await;
    let benchmark_set_id = benchmark_set["evaluation_set_id"].as_str().unwrap();
    let benchmark_run = send(
        &app,
        json_request(
            "POST",
            &format!("/api/language/evaluation-sets/{benchmark_set_id}/run"),
            &json!({"model_id":sft["model_id"],"max_new_tokens":4,"temperature":0.7,"seed":73,"use_rag":true}).to_string(),
        ),
    )
    .await;
    assert_eq!(benchmark_run.status(), StatusCode::OK);
    let benchmark_run = json_body(benchmark_run).await;
    assert_eq!(benchmark_run["partition"], "test");
    assert_eq!(benchmark_run["used_for_gradient_updates"], false);
    assert_eq!(
        benchmark_run["category_summary"].as_array().unwrap().len(),
        6
    );
    let benchmark_run_id = benchmark_run["run_id"].as_str().unwrap().to_string();
    for case_index in 0..6 {
        let rating = send(
            &app,
            json_request(
                "POST",
                &format!("/api/language/evaluation-runs/{benchmark_run_id}/ratings"),
                &json!({"case_index":case_index,"human_rating":4,"review_note":"Đã đọc câu trả lời và đối chiếu rubric."}).to_string(),
            ),
        )
        .await;
        assert_eq!(rating.status(), StatusCode::OK);
    }
    let missing_reviewer_auth = send(
        &app,
        json_request(
            "POST",
            &format!(
                "/api/language/transformer/chat/candidates/{}/promote",
                sft["model_id"].as_str().unwrap()
            ),
            &json!({"approve":true,"reviewer":"integration-test-reviewer"}).to_string(),
        ),
    )
    .await;
    assert_eq!(missing_reviewer_auth.status(), StatusCode::FORBIDDEN);
    let missing_benchmark_approval = send_reviewer(
        &app,
        &format!(
            "/api/language/transformer/chat/candidates/{}/promote",
            sft["model_id"].as_str().unwrap()
        ),
        &json!({"approve":true,"reviewer":"untrusted-display-name"}).to_string(),
    )
    .await;
    assert_eq!(missing_benchmark_approval.status(), StatusCode::CONFLICT);
    let status_without_benchmark = json_body(send(&app, get_request("/api/language")).await).await;
    assert_eq!(
        status_without_benchmark["conversation_pipeline"]["latest_instruction_available"],
        false
    );
    let candidate_checkpoint = PathBuf::from(sft["checkpoint"].as_str().unwrap());
    let candidate_bytes = fs::read(&candidate_checkpoint).unwrap();
    let mut tampered_bytes = candidate_bytes.clone();
    tampered_bytes.push(b' ');
    fs::write(&candidate_checkpoint, tampered_bytes).unwrap();
    let tampered_promotion = send_reviewer(
        &app,
        &format!(
            "/api/language/transformer/chat/candidates/{}/promote",
            sft["model_id"].as_str().unwrap()
        ),
        &json!({"approve":true,"reviewer":"untrusted-display-name","benchmark_run_id":benchmark_run_id}).to_string(),
    )
    .await;
    assert_eq!(tampered_promotion.status(), StatusCode::CONFLICT);
    fs::write(&candidate_checkpoint, candidate_bytes).unwrap();
    let rejected_approval = send_reviewer(
        &app,
        &format!(
            "/api/language/transformer/chat/candidates/{}/promote",
            sft["model_id"].as_str().unwrap()
        ),
        &json!({"approve":false,"reviewer":"untrusted-display-name"}).to_string(),
    )
    .await;
    assert_eq!(rejected_approval.status(), StatusCode::BAD_REQUEST);
    let promotion = send_reviewer(
        &app,
        &format!(
            "/api/language/transformer/chat/candidates/{}/promote",
            sft["model_id"].as_str().unwrap()
        ),
        &json!({"approve":true,"reviewer":"untrusted-display-name","benchmark_run_id":benchmark_run_id,"notes":"Verified held-out evaluation, six-domain conversation benchmark and provenance."}).to_string(),
    )
    .await;
    let promotion_status = promotion.status();
    let promotion_body = json_body(promotion).await;
    assert_eq!(
        promotion_status,
        StatusCode::CONFLICT,
        "synthetic fixture must not bypass production eligibility: {promotion_body}"
    );
    let history = send(&app, get_request("/api/language/training-history")).await;
    assert_eq!(history.status(), StatusCode::OK);
    let history = json_body(history).await;
    assert!(history["runs"].as_array().unwrap().iter().any(|run| {
        run["model_id"] == sft["model_id"] && run["status"] == "candidate_pending_approval"
    }));

    let language_status = send(&app, get_request("/api/language")).await;
    assert_eq!(language_status.status(), StatusCode::OK);
    let language_status = json_body(language_status).await;
    assert_eq!(
        language_status["conversation_pipeline"]["latest_instruction_available"],
        false
    );
    let production_generation = send(
        &app,
        json_request(
            "POST",
            "/api/language/transformer/chat/generate",
            &json!({
                "model_id": sft["model_id"],
                "message": "Chào Hana",
                "max_new_tokens": 4,
                "temperature": 0.7,
                "seed": 7
            })
            .to_string(),
        ),
    )
    .await;
    assert_eq!(production_generation.status(), StatusCode::CONFLICT);

    let second_export = send(
        &app,
        json_request(
            "POST",
            &format!("/api/language/corpus/{corpus_id}/export"),
            "{\"seed\":43}",
        ),
    )
    .await;
    assert_eq!(second_export.status(), StatusCode::OK);
    let second_export = json_body(second_export).await["export"].clone();
    let mismatched_sft = json!({
        "export_id":second_export["export_id"],
        "base_model_id":pretrain["model_id"],
        "epochs":1,
        "learning_rate":0.0003,
        "seed":42
    });
    let mismatch = send(
        &app,
        json_request(
            "POST",
            "/api/language/transformer/chat/train-from-export",
            &mismatched_sft.to_string(),
        ),
    )
    .await;
    assert_eq!(mismatch.status(), StatusCode::CONFLICT);

    let derived = send(
        &app,
        json_request(
            "POST",
            &format!("/api/language/corpus/{corpus_id}/derive-sft"),
            "{}",
        ),
    )
    .await;
    assert_eq!(derived.status(), StatusCode::OK);
    let derived = json_body(derived).await;
    assert_eq!(derived["record_count"], 9);
    assert_eq!(derived["approved_count"], 0);
    assert_eq!(derived["pending_count"], 9);
    assert_eq!(derived["unverified_license_count"], 9);
    let derived_detail = send(
        &app,
        get_request(&format!(
            "/api/language/corpus/{}",
            derived["corpus_id"].as_str().unwrap()
        )),
    )
    .await;
    assert_eq!(derived_detail.status(), StatusCode::OK);
    let derived_detail = json_body(derived_detail).await;
    assert_eq!(derived_detail["parent_corpus_id"], corpus_id);
    assert_eq!(derived_detail["records"][0]["review"]["status"], "pending");
    assert_eq!(
        derived_detail["records"][0]["source_license_verified"],
        false
    );
    assert_eq!(derived_detail["records"][0]["task_type"], "contextual_qa");
    assert!(
        derived_detail["records"][0]["response"]
            .as_str()
            .unwrap()
            .len()
            >= 40
    );
}

#[tokio::test]
async fn collected_vietnamese_wikipedia_seed_passes_corpus_schema_and_stays_pending() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../data/raw/text/vi/wikipedia_vi_candidates.jsonl");
    let contents = std::fs::read_to_string(&path).expect("collected candidate corpus exists");
    let temp = tempfile::tempdir().unwrap();
    let app = build_router(demo_state(false).with_root(temp.path()));
    let response = send(
        &app,
        Request::builder()
            .method("POST")
            .uri("/api/language/corpus?filename=wikipedia_vi_candidates.jsonl")
            .header("content-type", "application/x-ndjson")
            .body(Body::from(contents))
            .unwrap(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = json_body(response).await;
    assert_eq!(body["record_count"], 44);
    assert_eq!(body["approved_count"], 0);
    assert_eq!(body["pending_count"], 44);
    assert_eq!(body["status"], "pending_review");
    assert_eq!(body["domain_counts"].as_object().unwrap().len(), 11);
    assert_eq!(body["task_counts"]["pretraining_text"], 44);
    assert_eq!(body["unverified_license_count"], 44);
    let corpus_id = body["corpus_id"].as_str().unwrap();
    let quality = send(
        &app,
        get_request(&format!("/api/language/corpus/{corpus_id}/quality")),
    )
    .await;
    assert_eq!(quality.status(), StatusCode::OK);
    let quality = json_body(quality).await;
    assert_eq!(quality["record_count"], 44);
    assert_eq!(quality["review_status_counts"]["pending"], 44);
    assert_eq!(quality["review_status_counts"]["approved"], 0);
    assert_eq!(quality["review_status_counts"]["needs_revision"], 0);
    assert_eq!(quality["review_status_counts"]["rejected"], 0);
    assert_eq!(quality["license_unverified_count"], 44);
    assert_eq!(quality["license_evidence_missing_count"], 44);
    assert_eq!(quality["split"]["approved_exportable_records"], 0);
    assert_eq!(quality["split"]["ready"], false);
    assert_eq!(quality["export_readiness"]["ready"], false);
    assert!(!quality["export_readiness"]["blocking_reasons"]
        .as_array()
        .unwrap()
        .is_empty());
}

#[tokio::test]
async fn knowledge_base_bm25_search_requires_approval_and_verifies_source_hash() {
    let temp = tempfile::tempdir().unwrap();
    let app = build_router(demo_state(false).with_root(temp.path()));
    let upload = json!({
        "title":"Tài liệu Rust ownership",
        "publisher":"Rust Project",
        "source_url":"https://doc.rust-lang.org/book/ch04-00-understanding-ownership.html",
        "license":"CC-BY-4.0",
        "license_url":"https://creativecommons.org/licenses/by/4.0/",
        "content":"Rust ownership là hệ thống quản lý quyền sở hữu bộ nhớ. Mỗi giá trị có một owner. Borrowing cho phép mượn tham chiếu mà không chuyển quyền sở hữu."
    });
    let mut unlicensed = upload.clone();
    unlicensed["license"] = json!("ALL-RIGHTS-RESERVED");
    let response = send(
        &app,
        json_request("POST", "/api/language/knowledge", &unlicensed.to_string()),
    )
    .await;
    assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);

    let response = send(
        &app,
        json_request("POST", "/api/language/knowledge", &upload.to_string()),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let document = json_body(response).await;
    assert_eq!(document["status"], "pending_review");
    let document_id = document["document_id"].as_str().unwrap().to_owned();

    let search_body = json!({"query":"Rust ownership quyền sở hữu bộ nhớ","top_k":3});
    let response = send(
        &app,
        json_request(
            "POST",
            "/api/language/knowledge/search",
            &search_body.to_string(),
        ),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        json_body(response).await["count"],
        0,
        "pending sources must not be retrievable"
    );

    let review =
        json!({"approved":true,"reviewer":"teacher","notes":"Đã kiểm tra nguồn và quyền sử dụng."});
    let response = send(
        &app,
        json_request(
            "POST",
            &format!("/api/language/knowledge/{document_id}/review"),
            &review.to_string(),
        ),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);

    let response = send(
        &app,
        json_request(
            "POST",
            "/api/language/knowledge/search",
            &search_body.to_string(),
        ),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let results = json_body(response).await;
    assert_eq!(results["retrieval"], "BM25");
    assert_eq!(results["count"], 1);
    assert_eq!(results["results"][0]["title"], "Tài liệu Rust ownership");
    assert!(results["results"][0]["citation_id"]
        .as_str()
        .unwrap()
        .starts_with(&document_id));
    assert!(results["results"][0]["snippet"]
        .as_str()
        .unwrap()
        .contains("quyền sở hữu"));

    let source_path = temp
        .path()
        .join("data/language/knowledge")
        .join(&document_id)
        .join("source.txt");
    fs::write(&source_path, "tampered source").unwrap();
    let response = send(
        &app,
        json_request(
            "POST",
            "/api/language/knowledge/search",
            &search_body.to_string(),
        ),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        json_body(response).await["count"],
        0,
        "tampered source must be excluded from retrieval"
    );
    fs::write(&source_path, upload["content"].as_str().unwrap()).unwrap();
    let chunks_path = source_path.with_file_name("chunks.jsonl");
    fs::write(
        &chunks_path,
        "{\"chunk_index\":0,\"text\":\"forged content\"}\n",
    )
    .unwrap();
    let response = send(
        &app,
        json_request(
            "POST",
            "/api/language/knowledge/search",
            &search_body.to_string(),
        ),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        json_body(response).await["count"],
        0,
        "tampered derived chunks must be excluded from retrieval"
    );
}

const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

fn image_state(root: &Path) -> AppState {
    AppState::from_checkpoint(root.join("models/checkpoints/best.json"), None)
        .with_root(root)
        .with_registry_dir(root.join("models/registry"))
        .with_api_key(Some("image-secret".to_string()))
}

#[tokio::test]
async fn image_lab_requires_auth_and_reports_missing_artifacts() {
    let dir = tempfile::tempdir().unwrap();
    let app = build_router(image_state(dir.path()));

    let response = send(&app, get_request("/api/images")).await;
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

    let key = [("x-api-key", "image-secret")];
    let response = send_with_headers(&app, "GET", "/api/images", None, &key).await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = json_body(response).await;
    assert_eq!(body["dataset"]["exists"], false);
    assert_eq!(body["classifier"]["checkpoint_exists"], false);
    assert_eq!(body["vae"]["checkpoint_exists"], false);
    assert_eq!(body["generated"], Value::Null);
    assert!(!body["limitations"].as_array().unwrap().is_empty());
    assert_eq!(
        body["supported_decode_formats"],
        json!(["png", "jpeg", "bmp", "gif", "webp"])
    );

    // Missing dataset / checkpoint errors are explicit 404s, not fake results.
    let response = send_with_headers(
        &app,
        "POST",
        "/api/images/classifier/train",
        Some(r#"{"epochs":2}"#),
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    let response = send_with_headers(
        &app,
        "POST",
        "/api/images/vae/train",
        Some(r#"{"epochs":2}"#),
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    let response = send_with_headers(
        &app,
        "POST",
        "/api/images/classifier/predict",
        Some(r#"{"image":"data/raw/images/shapes/circle/0000.png"}"#),
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    let response = send_with_headers(
        &app,
        "POST",
        "/api/images/vae/generate",
        Some(r#"{"samples_per_class":1}"#),
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn image_lab_end_to_end_dataset_train_predict_train_vae_generate() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let app = build_router(image_state(root));
    let key = [("x-api-key", "image-secret")];
    let response = send_with_headers(
        &app,
        "POST",
        "/api/images/classifier/predict-batch",
        Some(r#"{"top_k":2}"#),
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::NOT_FOUND);

    // 1. Synthetic PNG dataset.
    let response = send_with_headers(
        &app,
        "POST",
        "/api/images/dataset",
        Some(r#"{"per_class":10,"image_size":24,"seed":42}"#),
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = json_body(response).await;
    assert_eq!(body["total_images"], 30);
    assert_eq!(body["classes"], json!(["circle", "square", "cross"]));
    assert_eq!(body["auto_config"]["enabled"], true);
    assert_eq!(body["auto_config"]["workload"], "image_dataset");
    assert!(root
        .join("reports/images/shapes-dataset-auto.json")
        .is_file());
    assert!(root
        .join("data/raw/images/shapes/circle/0000.png")
        .is_file());
    assert!(root.join("data/raw/images/shapes/manifest.json").is_file());

    // Invalid config and traversal attempts are rejected with 400.
    let response = send_with_headers(
        &app,
        "POST",
        "/api/images/dataset",
        Some(r#"{"classes":["circle"],"per_class":0}"#),
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let response = send_with_headers(
        &app,
        "POST",
        "/api/images/classifier/train",
        Some(r#"{"data_dir":"../outside"}"#),
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);

    // 2. Preview one dataset image with the API key.
    let response = send_with_headers(
        &app,
        "GET",
        "/api/images/dataset/file?path=circle/0000.png",
        None,
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response.headers()[axum::http::header::CONTENT_TYPE],
        "image/png"
    );
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert_eq!(&bytes[..8], &PNG_SIGNATURE);
    for bad in ["../models/x.png", "..%2F..%2FCargo.toml", "manifest.json"] {
        let response = send_with_headers(
            &app,
            "GET",
            &format!("/api/images/dataset/file?path={bad}"),
            None,
            &key,
        )
        .await;
        assert!(
            matches!(
                response.status(),
                StatusCode::BAD_REQUEST | StatusCode::NOT_FOUND
            ),
            "preview path {bad} produced {}",
            response.status()
        );
    }
    let response = send_with_headers(
        &app,
        "GET",
        "/api/images/dataset/file?path=circle/missing.png",
        None,
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::NOT_FOUND);

    // 3. Train the image classifier.
    let response = send_with_headers(
        &app,
        "POST",
        "/api/images/classifier/train",
        Some(r#"{"epochs":30,"image_size":16,"hidden_size":24,"batch_size":10,"seed":42}"#),
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = json_body(response).await;
    assert_eq!(
        body["metadata"]["classes"],
        json!(["circle", "cross", "square"])
    );
    assert_eq!(body["metadata"]["epochs_run"], 30);
    assert!(
        body["metadata"]["best_val_accuracy"].as_f64().unwrap() >= 0.8,
        "classifier accuracy too low: {body}"
    );
    assert_eq!(body["history"].as_array().unwrap().len(), 30);
    assert!(root.join("models/image/shapes-classifier.json").is_file());
    assert!(root.join("reports/images/shapes-classifier.json").is_file());

    let response = send_with_headers(
        &app,
        "POST",
        "/api/images/classifier/train",
        Some(r#"{"epochs":0}"#),
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);

    // 4. Predict a dataset image.
    let response = send_with_headers(
        &app,
        "POST",
        "/api/images/classifier/predict",
        Some(r#"{"image":"data/raw/images/shapes/circle/0000.png","top_k":3}"#),
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = json_body(response).await;
    assert_eq!(body["predicted_class"], "circle");
    let probabilities = body["probabilities"].as_array().unwrap();
    assert_eq!(probabilities.len(), 3);
    assert_eq!(probabilities[0]["class"], "circle");
    let total: f64 = probabilities
        .iter()
        .map(|item| item["probability"].as_f64().unwrap())
        .sum();
    assert!((total - 1.0).abs() < 1e-4, "probabilities must sum to 1");
    assert!(
        (probabilities[0]["probability"].as_f64().unwrap() - body["confidence"].as_f64().unwrap())
            .abs()
            < 1e-9
    );

    let response = send_with_headers(
        &app,
        "POST",
        "/api/images/classifier/predict",
        Some(r#"{"image":"../Cargo.toml"}"#),
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let response = send_with_headers(
        &app,
        "POST",
        "/api/images/classifier/predict",
        Some(r#"{"image":"data/raw/images/shapes/circle/nope.png"}"#),
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::NOT_FOUND);

    // 5. Train the tiny class-conditional VAE.
    let response = send_with_headers(
        &app,
        "POST",
        "/api/images/vae/train",
        Some(r#"{"epochs":20,"image_size":16,"hidden_size":32,"latent_dim":4,"batch_size":10,"seed":42}"#),
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = json_body(response).await;
    assert_eq!(
        body["metadata"]["classes"],
        json!(["circle", "cross", "square"])
    );
    assert_eq!(body["metadata"]["epochs_run"], 20);
    assert_eq!(body["history"].as_array().unwrap().len(), 20);
    assert!(body["metadata"]["final_val_mse"].as_f64().unwrap() < 0.12);
    assert!(root.join("models/image/shapes-vae.json").is_file());
    assert!(root.join("reports/images/shapes-vae.json").is_file());

    // 6. Generate samples and fetch one PNG back through the protected route.
    let response = send_with_headers(
        &app,
        "POST",
        "/api/images/vae/generate",
        Some(r#"{"samples_per_class":1,"scale":2,"seed":7}"#),
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let manifest = json_body(response).await;
    assert_eq!(manifest["auto_config"]["enabled"], true);
    assert_eq!(manifest["auto_config"]["workload"], "image_generate");
    assert!(root.join("reports/images/generated-auto.json").is_file());
    assert_eq!(manifest["items"].as_array().unwrap().len(), 3);
    assert_eq!(
        (manifest["width"].as_u64(), manifest["height"].as_u64()),
        (Some(32), Some(32))
    );
    let first = &manifest["items"][0];
    let file = first["file"].as_str().unwrap().to_string();
    let response = send_with_headers(
        &app,
        "GET",
        &format!("/api/images/generated/{file}"),
        None,
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response.headers()[axum::http::header::CONTENT_TYPE],
        "image/png"
    );
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert_eq!(&bytes[..8], &PNG_SIGNATURE);
    assert_eq!(
        format!("{:x}", Sha256::digest(&bytes)),
        first["sha256"].as_str().unwrap()
    );

    // Unauthenticated fetch is refused; bad names and unknown classes fail cleanly.
    let response = send(&app, get_request(&format!("/api/images/generated/{file}"))).await;
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    let response =
        send_with_headers(&app, "GET", "/api/images/generated/notes.txt", None, &key).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let response =
        send_with_headers(&app, "GET", "/api/images/generated/missing.png", None, &key).await;
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    let response = send_with_headers(
        &app,
        "POST",
        "/api/images/vae/generate",
        Some(r#"{"samples_per_class":1,"classes":["triangle"]}"#),
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let response = send_with_headers(
        &app,
        "POST",
        "/api/images/vae/generate",
        Some(r#"{"samples_per_class":1,"scale":0}"#),
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);

    // Status endpoint now reflects all stored artifacts.
    let response = send_with_headers(&app, "GET", "/api/images", None, &key).await;
    let status = json_body(response).await;
    assert_eq!(status["dataset"]["exists"], true);
    assert_eq!(status["classifier"]["checkpoint_exists"], true);
    assert_eq!(status["vae"]["checkpoint_exists"], true);
    assert_eq!(status["dataset_auto_config"]["workload"], "image_dataset");
    assert_eq!(status["generate_auto_config"]["workload"], "image_generate");
    assert!(status["generated"]["items"].as_array().unwrap().len() == 3);

    // Auto Tune derives image hyperparameters from the actual dataset and host profile.
    let response = send_with_headers(
        &app,
        "POST",
        "/api/images/classifier/train",
        Some(r#"{"auto":true}"#),
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let auto_classifier = json_body(response).await;
    assert_eq!(auto_classifier["auto_config"]["enabled"], true);
    assert_eq!(
        auto_classifier["auto_config"]["workload"],
        "image_classifier"
    );
    assert_eq!(auto_classifier["auto_config"]["hint"]["images"], 30);
    assert_eq!(auto_classifier["auto_config"]["selected"]["image_size"], 16);
    assert!(
        auto_classifier["auto_config"]["rationale"]
            .as_array()
            .unwrap()
            .len()
            >= 3
    );
    assert!(root
        .join("reports/images/shapes-classifier-auto.json")
        .is_file());

    let response = send_with_headers(
        &app,
        "POST",
        "/api/images/vae/train",
        Some(r#"{"auto":true}"#),
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let auto_vae = json_body(response).await;
    assert_eq!(auto_vae["auto_config"]["enabled"], true);
    assert_eq!(auto_vae["auto_config"]["workload"], "image_vae");
    assert_eq!(auto_vae["auto_config"]["hint"]["classes"], 3);
    assert!(
        auto_vae["auto_config"]["selected"]["epochs"]
            .as_u64()
            .unwrap()
            > 0
    );
    assert!(root.join("reports/images/shapes-vae-auto.json").is_file());

    let response = send_with_headers(&app, "GET", "/api/images", None, &key).await;
    let status = json_body(response).await;
    assert_eq!(status["job"]["running"], false);
    assert_eq!(
        status["classifier"]["auto_config"]["workload"],
        "image_classifier"
    );
    assert_eq!(status["vae"]["auto_config"]["workload"], "image_vae");
    assert!(
        status["auto_previews"]["classifier"]["selected"]["batch_size"]
            .as_u64()
            .unwrap()
            > 0
    );
}

#[tokio::test]
async fn register_model_without_checkpoint_uses_currently_served_checkpoint() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let initial = softmax_checkpoint(vec![0.0; 12], [20.0, 0.0, 0.0], 0.6);
    let replacement = softmax_checkpoint(vec![0.0; 12], [0.0, 20.0, 0.0], 0.9);
    replacement.save(&root.join("replacement.json")).unwrap();

    let state = AppState::from_checkpoint(root.join("models/checkpoints/best.json"), Some(initial))
        .with_root(root)
        .with_registry_dir(root.join("models/registry"));
    let app = build_router(state);

    let response = send(
        &app,
        json_request(
            "POST",
            "/models",
            r#"{"name":"alpha","checkpoint":"replacement.json","serve":true}"#,
        ),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);

    let response = send(
        &app,
        json_request("POST", "/models", r#"{"name":"copy","serve":false}"#),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = json_body(response).await;
    assert_eq!(body["registered"]["version"], 1);
    let copied = Checkpoint::load(&root.join("models/registry/copy/v1.json")).unwrap();
    assert_eq!(
        copied.metadata.val_accuracy, 0.9,
        "default copy must register the currently served checkpoint, not the stale default path"
    );
}

#[tokio::test]
async fn image_lab_uploaded_images_feed_training_and_prediction() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let app = build_router(image_state(root));
    let key = [("x-api-key", "image-secret")];

    // Base synthetic dataset: two classes, 4 images each at 16 px.
    let response = send_with_headers(
        &app,
        "POST",
        "/api/images/dataset",
        Some(r#"{"classes":["circle","square"],"per_class":4,"image_size":16,"seed":7}"#),
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);

    let circle_bytes = fs::read(root.join("data/raw/images/shapes/circle/0000.png")).unwrap();
    let circle_alt = fs::read(root.join("data/raw/images/shapes/circle/0001.png")).unwrap();
    let square_bytes = fs::read(root.join("data/raw/images/shapes/square/0000.png")).unwrap();

    // Prediction upload before training is an explicit 404.
    let response = send_raw_upload(
        &app,
        "/api/images/classifier/predict-upload?filename=probe.png",
        circle_bytes.clone(),
        Some("image-secret"),
    )
    .await;
    assert_eq!(response.status(), StatusCode::NOT_FOUND);

    // Unauthenticated upload is refused.
    let response = send_raw_upload(
        &app,
        "/api/images/dataset/upload?class=ring&filename=ring.png",
        circle_bytes.clone(),
        None,
    )
    .await;
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

    // Upload two images under a new class; they must appear in status and training.
    let response = send_raw_upload(
        &app,
        "/api/images/dataset/upload?class=ring&filename=ring%20one.PNG",
        circle_bytes.clone(),
        Some("image-secret"),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let uploaded = json_body(response).await;
    assert_eq!(uploaded["class"], "ring");
    assert_eq!(
        (uploaded["width"].as_u64(), uploaded["height"].as_u64()),
        (Some(16), Some(16))
    );
    let first_path = uploaded["path"].as_str().unwrap().to_string();
    assert!(
        first_path.starts_with("ring/ring_one_"),
        "unexpected path: {first_path}"
    );
    assert!(first_path.ends_with(".png"));
    assert_eq!(
        uploaded["sha256"],
        format!("{:x}", Sha256::digest(&circle_bytes))
    );
    assert!(root
        .join("data/raw/images/shapes")
        .join(&first_path)
        .is_file());

    let response = send_raw_upload(
        &app,
        "/api/images/dataset/upload?class=ring&filename=ring-two.png",
        square_bytes.clone(),
        Some("image-secret"),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let uploaded_second = json_body(response).await;
    assert_eq!(uploaded_second["dataset_uploads"], 2);
    assert!(root.join("data/raw/images/shapes/uploads.json").is_file());

    // Preview the uploaded dataset image through the existing protected route.
    let response = send_with_headers(
        &app,
        "GET",
        &format!("/api/images/dataset/file?path={first_path}"),
        None,
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response.headers()[axum::http::header::CONTENT_TYPE],
        "image/png"
    );

    // Invalid uploads are rejected without writing dataset entries.
    for (uri, bytes) in [
        (
            "/api/images/dataset/upload?class=../evil&filename=x.png",
            circle_bytes.clone(),
        ),
        (
            "/api/images/dataset/upload?class=Ring&filename=x.png",
            circle_bytes.clone(),
        ),
        (
            "/api/images/dataset/upload?class=ring&filename=../x.png",
            circle_bytes.clone(),
        ),
        (
            "/api/images/dataset/upload?class=ring&filename=notes.txt",
            circle_bytes.clone(),
        ),
        (
            "/api/images/dataset/upload?class=ring&filename=fake.png",
            b"not an image".to_vec(),
        ),
        (
            "/api/images/dataset/upload?class=ring&filename=empty.png",
            Vec::new(),
        ),
        (
            "/api/images/dataset/upload?class=ring&filename=anim.gif",
            b"GIF89a\x01\x00\x01\x00".to_vec(),
        ),
    ] {
        let response = send_raw_upload(&app, uri, bytes, Some("image-secret")).await;
        assert_eq!(
            response.status(),
            StatusCode::BAD_REQUEST,
            "uri {uri} should be rejected"
        );
    }
    let status = json_body(send_with_headers(&app, "GET", "/api/images", None, &key).await).await;
    assert_eq!(status["dataset"]["uploaded_count"], 2);
    assert_eq!(status["dataset"]["uploads"].as_array().unwrap().len(), 2);
    assert_eq!(status["dataset"]["max_upload_bytes"], 16 * 1024 * 1024);

    // Train the classifier: the uploaded "ring" class must be included.
    let response = send_with_headers(
        &app,
        "POST",
        "/api/images/classifier/train",
        Some(r#"{"epochs":16,"image_size":16,"hidden_size":24,"batch_size":8,"seed":7}"#),
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let trained = json_body(response).await;
    assert_eq!(
        trained["metadata"]["classes"],
        json!(["circle", "ring", "square"])
    );
    assert_eq!(trained["dataset"]["class_counts"]["ring"], 2);

    // Classify an uploaded probe image without writing into the dataset folder.
    for uri in [
        "/api/images/classifier/predict-upload?filename=../probe.png",
        "/api/images/classifier/predict-upload?filename=probe.tiff",
        "/api/images/classifier/predict-upload?filename=probe.png&top_k=0",
        "/api/images/classifier/predict-upload?filename=probe.png&top_k=257",
    ] {
        let response = send_raw_upload(&app, uri, circle_bytes.clone(), Some("image-secret")).await;
        assert_eq!(
            response.status(),
            StatusCode::BAD_REQUEST,
            "uri {uri} should be rejected"
        );
    }
    // GIF is an accepted upload extension now; the stored format is sniffed
    // from the actual PNG bytes, so a ".gif"-named PNG upload succeeds.
    let response = send_raw_upload(
        &app,
        "/api/images/classifier/predict-upload?filename=probe.gif",
        circle_bytes.clone(),
        Some("image-secret"),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);

    let response = send_raw_upload(
        &app,
        "/api/images/classifier/predict-upload?filename=probe.png",
        b"not an image".to_vec(),
        Some("image-secret"),
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);

    let response = send_raw_upload(
        &app,
        "/api/images/classifier/predict-upload?filename=My%20Probe.PNG&top_k=3",
        circle_alt.clone(),
        Some("image-secret"),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let prediction = json_body(response).await;
    assert_eq!(prediction["source_filename"], "My Probe.PNG");
    assert_eq!(
        (prediction["width"].as_u64(), prediction["height"].as_u64()),
        (Some(16), Some(16))
    );
    let stored_path = prediction["path"].as_str().unwrap().to_string();
    assert!(
        stored_path.starts_with("data/raw/images/uploads/my_probe_"),
        "unexpected stored path: {stored_path}"
    );
    assert!(root.join(&stored_path).is_file());
    assert_eq!(stored_path, prediction["uploaded_path"].as_str().unwrap());
    let probs = prediction["probabilities"].as_array().unwrap();
    assert_eq!(probs.len(), 3);
    for pair in probs.windows(2) {
        assert!(
            pair[0]["probability"].as_f64().unwrap() >= pair[1]["probability"].as_f64().unwrap(),
            "probabilities must be sorted descending"
        );
    }
    let total: f64 = probs
        .iter()
        .map(|item| item["probability"].as_f64().unwrap())
        .sum();
    assert!((total - 1.0).abs() < 1e-4);
    assert!(
        (prediction["confidence"].as_f64().unwrap() - probs[0]["probability"].as_f64().unwrap())
            .abs()
            < 1e-9
    );
    let predicted = prediction["predicted_class"].as_str().unwrap();
    assert!(["circle", "ring", "square"].contains(&predicted));

    // top_k truncates the returned probabilities after sorting.
    let response = send_raw_upload(
        &app,
        "/api/images/classifier/predict-upload?filename=My%20Probe.PNG&top_k=1",
        circle_alt.clone(),
        Some("image-secret"),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let top_one = json_body(response).await;
    let one_prob = top_one["probabilities"].as_array().unwrap();
    assert_eq!(one_prob.len(), 1);
    assert_eq!(one_prob[0]["class"], predicted);
    assert!(
        (top_one["confidence"].as_f64().unwrap() - one_prob[0]["probability"].as_f64().unwrap())
            .abs()
            < 1e-9
    );

    // The default predict endpoint still accepts workspace-relative paths.
    let response = send_with_headers(
        &app,
        "POST",
        "/api/images/classifier/predict",
        Some(&format!(r#"{{"image":"{stored_path}","top_k":2}}"#)),
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let from_path = json_body(response).await;
    assert_eq!(from_path["predicted_class"], prediction["predicted_class"]);
}

#[tokio::test]
async fn image_inbox_accepts_multiple_unlabeled_images_and_persists_cluster_report() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let app = build_router(image_state(root));
    let key = [("x-api-key", "image-secret")];
    let response = send_with_headers(
        &app,
        "POST",
        "/api/images/dataset",
        Some(r#"{"classes":["circle","square"],"per_class":3,"image_size":16,"seed":31}"#),
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let circle = fs::read(root.join("data/raw/images/shapes/circle/0000.png")).unwrap();
    let square = fs::read(root.join("data/raw/images/shapes/square/0000.png")).unwrap();
    for (name, bytes) in [("circle.png", circle), ("square.png", square)] {
        let response = send_raw_upload(
            &app,
            &format!("/api/images/inbox/upload?filename={name}"),
            bytes,
            Some("image-secret"),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = json_body(response).await;
        let path = body["path"].as_str().unwrap();
        assert!(path.starts_with("data/raw/images/uploads/"));
    }
    let response = send_with_headers(
        &app,
        "POST",
        "/api/images/cluster",
        Some(r#"{"clusters":2,"feature_size":16}"#),
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let report = json_body(response).await;
    assert_eq!(report["report"]["image_count"], 2);
    assert_eq!(report["report"]["clusters"].as_array().unwrap().len(), 2);
    assert!(root.join("reports/images/auto-clusters.json").is_file());
    let status = send_with_headers(&app, "GET", "/api/images", None, &key).await;
    assert_eq!(status.status(), StatusCode::OK);
    let status = json_body(status).await;
    assert_eq!(status["image_inbox_count"], 2);
    assert_eq!(status["clustering"]["image_count"], 2);

    // Train the existing small classifier, then batch-predict the inbox.
    let response = send_with_headers(
        &app,
        "POST",
        "/api/images/classifier/train",
        Some(r#"{"epochs":3,"image_size":16,"hidden_size":8,"batch_size":4,"seed":19}"#),
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    // Simulate a damaged file appearing after upload; valid images must still succeed.
    fs::write(
        root.join("data/raw/images/uploads/broken.png"),
        b"not a png",
    )
    .unwrap();
    let response = send_with_headers(
        &app,
        "POST",
        "/api/images/classifier/predict-batch",
        Some(r#"{"top_k":2}"#),
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let batch = json_body(response).await;
    assert_eq!(batch["report"]["image_count"], 3);
    assert_eq!(batch["report"]["success_count"], 2);
    assert_eq!(batch["report"]["failure_count"], 1);
    assert_eq!(batch["report"]["label_status"], "automatically_triaged");
    assert!(batch["report"]["model_quality_gate"]["passed"].is_boolean());
    assert!(batch["report"]["auto_labeled_count"].is_number());
    assert!(batch["report"]["quarantined_count"].is_number());
    assert!(batch["report"]["items"]
        .as_array()
        .unwrap()
        .iter()
        .any(|item| item["status"] == "error"));
    let report_path = batch["report_path"].as_str().unwrap();
    assert!(root.join(report_path).is_file());
    assert!(!root.join("data/raw/images/shapes/broken").exists());

    // Invalid top_k is rejected before attempting prediction.
    let response = send_with_headers(
        &app,
        "POST",
        "/api/images/classifier/predict-batch",
        Some(r#"{"top_k":0}"#),
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);

    // Low-quality models must quarantine every prediction instead of polluting training data.
    if batch["report"]["model_quality_gate"]["passed"] == false {
        assert_eq!(batch["report"]["auto_labeled_count"], 0);
        assert!(batch["report"]["items"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|item| item["status"] == "predicted")
            .all(|item| item["label_status"] == "quarantined"));
    }
    // The former manual-review endpoint is removed; labeling is now automatic and gated.
    let response = send_with_headers(
        &app,
        "POST",
        "/api/images/classifier/review",
        Some("{}"),
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::NOT_FOUND);

    // Empty inbox is reported clearly after the checkpoint exists.
    for entry in fs::read_dir(root.join("data/raw/images/uploads")).unwrap() {
        fs::remove_file(entry.unwrap().path()).unwrap();
    }
    let response = send_with_headers(
        &app,
        "POST",
        "/api/images/classifier/predict-batch",
        Some(r#"{"top_k":2}"#),
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
}

#[tokio::test]
async fn comfyui_adapter_is_local_only_and_validates_api_workflows() {
    let dir = tempfile::tempdir().unwrap();
    let app = build_router(image_state(dir.path()));
    let key = [("x-api-key", "image-secret")];
    let response = send_with_headers(&app, "GET", "/api/images/comfyui/status", None, &key).await;
    assert_eq!(response.status(), StatusCode::OK);
    let status = json_body(response).await;
    assert_eq!(status["privacy"], "local_only");
    assert_eq!(status["configured"], true);

    let response = send_with_headers(
        &app,
        "POST",
        "/api/images/comfyui/generate",
        Some(r#"{"workflow":{}}"#),
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn comfyui_multi_reference_requires_load_image_node_mapping() {
    let dir = tempfile::tempdir().unwrap();
    let app = build_router(image_state(dir.path()));
    let key = [("x-api-key", "image-secret")];
    let response = send_with_headers(
        &app,
        "POST",
        "/api/images/comfyui/generate",
        Some(r#"{"workflow":{"1":{"class_type":"LoadImage","inputs":{"image":""}}},"reference_query":"a red sports car","reference_limit":1,"reference_node_ids":[]}"#),
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn comfyui_ipadapter_graph_requires_mobileclip_reference_query() {
    let dir = tempfile::tempdir().unwrap();
    let app = build_router(image_state(dir.path()));
    let key = [("x-api-key", "image-secret")];
    let response = send_with_headers(
        &app,
        "POST",
        "/api/images/comfyui/generate",
        Some(r#"{"workflow":{"1":{"class_type":"KSampler","inputs":{"model":["9",0]}}},"multi_reference_graph":{"adapter_node_ids":["2"],"sampler_node_id":"1"}}"#),
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn mobileclip_sidecar_status_is_local_and_empty_semantic_batch_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let app = build_router(image_state(dir.path()));
    let key = [("x-api-key", "image-secret")];

    let response =
        send_with_headers(&app, "GET", "/api/images/mobileclip/status", None, &key).await;
    assert_eq!(response.status(), StatusCode::OK);
    let status = json_body(response).await;
    assert_eq!(status["privacy"], "local_only");

    let response = send_with_headers(
        &app,
        "POST",
        "/api/images/mobileclip/cluster",
        Some(r#"{"clusters":2}"#),
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
}

#[tokio::test]
async fn image_prompt_composer_builds_positive_and_negative_prompts() {
    let dir = tempfile::tempdir().unwrap();
    let app = build_router(image_state(dir.path()));
    let key = [("x-api-key", "image-secret")];
    let response = send_with_headers(
        &app,
        "POST",
        "/api/images/prompt/compose",
        Some(r#"{"description":"Một chú mèo cam bên cửa sổ","style":"3D illustration","aspect_ratio":"16:9"}"#),
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let result = json_body(response).await;
    assert!(result["prompt"]
        .as_str()
        .unwrap()
        .contains("Một chú mèo cam"));
    assert!(result["negative_prompt"]
        .as_str()
        .unwrap()
        .contains("blurry"));
    assert_eq!(result["aspect_ratio"], "16:9");

    let response = send_with_headers(
        &app,
        "POST",
        "/api/images/prompt/compose",
        Some(r#"{"description":"x"}"#),
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn image_memory_endpoint_starts_with_empty_local_index() {
    let dir = tempfile::tempdir().unwrap();
    let app = build_router(image_state(dir.path()));
    let key = [("x-api-key", "image-secret")];
    let response = send_with_headers(&app, "GET", "/api/images/memory", None, &key).await;
    assert_eq!(response.status(), StatusCode::OK);
    let memory = json_body(response).await;
    assert_eq!(memory["items"].as_array().unwrap().len(), 0);
}

#[tokio::test]
async fn mobileclip_image_text_match_rejects_empty_candidate_list() {
    let dir = tempfile::tempdir().unwrap();
    let app = build_router(image_state(dir.path()));
    let key = [("x-api-key", "image-secret")];
    let response = send_with_headers(
        &app,
        "POST",
        "/api/images/mobileclip/match-text",
        Some(r#"{"query_path":"data/raw/images/uploads/sample.png","candidates":[]}"#),
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn mobileclip_batch_classification_rejects_empty_candidate_list() {
    let dir = tempfile::tempdir().unwrap();
    let app = build_router(image_state(dir.path()));
    let key = [("x-api-key", "image-secret")];
    let response = send_with_headers(
        &app,
        "POST",
        "/api/images/mobileclip/classify-batch",
        Some(r#"{"candidates":[]}"#),
        &key,
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn evaluation_set_schema_tracks_six_benchmark_domains_and_partition() {
    let dir = tempfile::tempdir().unwrap();
    let app = build_router(demo_state(false).with_root(dir.path()));
    let categories = [
        "conversation",
        "general_knowledge",
        "reasoning",
        "coding",
        "rag_citations",
        "multi_turn_memory",
    ];
    let cases = categories
        .iter()
        .enumerate()
        .map(|(index, category)| {
            json!({
                "category": category,
                "instruction": format!("Câu hỏi benchmark {index}"),
                "expected_response": format!("Đáp án tham chiếu {index}"),
                "source_reference": format!("authored://benchmark/{index}"),
                "scoring_rubric": "Đánh giá độ chính xác và tính đầy đủ."
            })
        })
        .collect::<Vec<_>>();
    let response = send(
        &app,
        json_request(
            "POST",
            "/api/language/evaluation-sets",
            &json!({"name":"Hana benchmark schema test","partition":"test","cases":cases})
                .to_string(),
        ),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let metadata = json_body(response).await;
    assert_eq!(metadata["partition"], "test");
    assert_eq!(metadata["benchmark_version"], 1);
    assert_eq!(metadata["case_count"], 6);
    assert_eq!(metadata["training_eligible"], false);
    for category in categories {
        assert_eq!(metadata["category_counts"][category], 1);
    }
}

#[tokio::test]
async fn system_hardware_reports_honest_cpu_profile_and_image_presets() {
    let app = build_router(demo_state(false));
    let response = send(&app, get_request("/api/system/hardware")).await;
    assert_eq!(response.status(), StatusCode::OK);
    let value = json_body(response).await;
    assert_eq!(value["machine_scope"], "backend_host");
    assert!(value["refresh_policy"]
        .as_str()
        .unwrap()
        .contains("per_request"));
    assert_eq!(value["hardware"]["accelerator"], "cpu");
    assert_eq!(
        value["hardware"]["gpu_available"],
        !value["hardware"]["gpu_devices"]
            .as_array()
            .unwrap()
            .is_empty()
    );
    assert_eq!(value["hardware"]["gpu_backend_supported"], false);
    assert!(value["hardware"]["host_logical_cores"].as_u64().unwrap() >= 1);
    assert!(value["hardware"]["logical_cores"].as_u64().unwrap() >= 1);
    assert_eq!(value["hardware"]["accelerator"], "cpu");
    assert_eq!(value["hardware"]["training_parallelism"], "single_threaded");
    assert!(value["hardware"]["logical_cores"].as_u64().unwrap() >= 1);
    assert_eq!(value["auto"]["default_enabled"], true);
    assert_eq!(value["auto"]["image_previews"].as_array().unwrap().len(), 4);
    assert!(value["auto"]["policy"].as_array().unwrap().len() >= 2);
}

#[tokio::test]
async fn cluster_node_list_and_scheduler_preview_are_read_only_and_removal_requires_admin_key() {
    let dir = tempfile::tempdir().unwrap();
    let open_app = build_router(demo_state(false).with_root(dir.path()));

    let response = send(&open_app, get_request("/api/cluster/nodes")).await;
    assert_eq!(response.status(), StatusCode::OK);
    let nodes = json_body(response).await;
    assert_eq!(nodes["node_count"], 0);
    assert_eq!(nodes["dispatch_enabled"], false);

    let response = send(
        &open_app,
        json_request(
            "POST",
            "/api/cluster/scheduler/preview",
            r#"{"workload":"tabular","required_cpu_cores":1,"required_memory_mb":512}"#,
        ),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let preview = json_body(response).await;
    assert_eq!(preview["mode"], "preview_only");
    assert_eq!(preview["dispatch_enabled"], false);
    assert!(preview["selected_node"].is_null());

    let response = send(
        &open_app,
        Request::builder()
            .method("DELETE")
            .uri("/api/cluster/nodes/worker-01")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);

    let admin_app = build_router(
        demo_state(false)
            .with_root(dir.path())
            .with_api_key(Some("cluster-admin-secret".to_string())),
    );
    let response = send_with_headers(
        &admin_app,
        "DELETE",
        "/api/cluster/nodes/worker-01",
        None,
        &[("x-api-key", "cluster-admin-secret")],
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let removed = json_body(response).await;
    assert_eq!(removed["removed"], false);
}

#[tokio::test]
async fn system_resources_endpoint_reports_safety_policy_without_claiming_enforcement() {
    let app = build_router(demo_state(false));
    let response = send(&app, get_request("/api/system/resources")).await;
    assert_eq!(response.status(), StatusCode::OK);
    let value = json_body(response).await;
    assert_eq!(value["monitor"], "best_effort_live_telemetry");
    assert_eq!(value["automatic_enforcement"], false);
    assert!(value["snapshot"]["training_action"].is_string());
    assert!(value["snapshot"]["memory_pressure"].is_string());
    assert!(value["policy"]["critical_ram"].is_string());
}

//! Axum serving layer for Hana checkpoints, model registry and the embedded dashboard.
//!
//! - Public: `GET /health`, static dashboard (`/`, `/assets/*`).
//! - Protected when `HANA_API_KEY` is set (header `x-api-key` or `Authorization: Bearer`):
//!   `/predict`, `/predict/batch`, `/metrics`, `/models*`, `/api/*`.
//! - Every request is logged and counted; `GET /metrics` exposes JSON counters.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Instant, UNIX_EPOCH};

use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Path as AxumPath, Query, Request, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use hana::config::resolve_config;
use hana::data::dataset::load_split;
use hana::data::preprocess::prepare_data;
use hana::data::versioning::{list_versions, unix_timestamp};
use hana::evaluation::evaluate::{evaluate_model, macro_f1};
use hana::language::{
    train_language_model, train_transformer_language_model, LanguageCheckpoint,
    LanguageTrainConfig, TransformerCheckpoint, TransformerTrainConfig,
};
use hana::models::checkpoint::Checkpoint;
use hana::models::model::ModelKind;
use hana::models::registry::ModelRegistry;
use hana::models::softmax_regression::argmax;
use hana::training::train::train_model;
use ndarray::Array2;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

const MAX_ROWS: usize = 256;
const MAX_BATCH_ROWS: usize = 4096;
const MAX_DATASET_UPLOAD_BYTES: usize = 10 * 1024 * 1024;
const MAX_ASSET_UPLOAD_BYTES: usize = 100 * 1024 * 1024;
static NEXT_DATASET_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_ASSET_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_EXPERIMENT_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_LANGUAGE_MODEL_ID: AtomicU64 = AtomicU64::new(1);
static TRAINING_IN_PROGRESS: AtomicU64 = AtomicU64::new(0);
static LANGUAGE_TRAINING_IN_PROGRESS: AtomicU64 = AtomicU64::new(0);
static TRANSFORMER_TRAINING_IN_PROGRESS: AtomicU64 = AtomicU64::new(0);
const MAX_LANGUAGE_CORPUS_BYTES: usize = 5 * 1024 * 1024;

struct TrainingGuard;

impl TrainingGuard {
    fn acquire() -> Result<Self, ApiError> {
        TRAINING_IN_PROGRESS
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
            .map(|_| Self)
            .map_err(|_| {
                ApiError::new(
                    StatusCode::CONFLICT,
                    "Another training job is already running; wait for it to finish",
                )
            })
    }
}

impl Drop for TrainingGuard {
    fn drop(&mut self) {
        TRAINING_IN_PROGRESS.store(0, Ordering::Release);
    }
}

struct LanguageTrainingGuard;

impl LanguageTrainingGuard {
    fn acquire() -> Result<Self, ApiError> {
        LANGUAGE_TRAINING_IN_PROGRESS
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
            .map(|_| Self)
            .map_err(|_| {
                ApiError::new(
                    StatusCode::CONFLICT,
                    "A language-model training job is already running",
                )
            })
    }
}

impl Drop for LanguageTrainingGuard {
    fn drop(&mut self) {
        LANGUAGE_TRAINING_IN_PROGRESS.store(0, Ordering::Release);
    }
}

struct TransformerTrainingGuard;

impl TransformerTrainingGuard {
    fn acquire() -> Result<Self, ApiError> {
        TRANSFORMER_TRAINING_IN_PROGRESS
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
            .map(|_| Self)
            .map_err(|_| {
                ApiError::new(
                    StatusCode::CONFLICT,
                    "A Transformer training job is already running",
                )
            })
    }
}

impl Drop for TransformerTrainingGuard {
    fn drop(&mut self) {
        TRANSFORMER_TRAINING_IN_PROGRESS.store(0, Ordering::Release);
    }
}

const INDEX_HTML: &str = include_str!("../assets/index.html");
const APP_JS: &str = include_str!("../assets/app.js");
const STYLE_CSS: &str = include_str!("../assets/style.css");

// ---------------------------------------------------------------------------
// State, metrics and authentication
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct ServedInfo {
    pub source: &'static str,
    pub checkpoint: String,
    pub model_type: String,
    pub n_features: usize,
    pub n_classes: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version: Option<u32>,
    pub loaded_at: u64,
}

#[derive(Debug, Clone, Default)]
struct RouteMetrics {
    requests: u64,
    errors: u64,
    latency_ms_total: u64,
    latency_ms_max: u64,
}

#[derive(Debug)]
struct Metrics {
    started_at: u64,
    requests_total: AtomicU64,
    errors_total: AtomicU64,
    predictions_total: AtomicU64,
    latency_ms_total: AtomicU64,
    latency_ms_max: AtomicU64,
    in_flight: AtomicU64,
    routes: Mutex<BTreeMap<String, RouteMetrics>>,
}

impl Metrics {
    fn new() -> Self {
        Self {
            started_at: unix_timestamp(),
            requests_total: AtomicU64::new(0),
            errors_total: AtomicU64::new(0),
            predictions_total: AtomicU64::new(0),
            latency_ms_total: AtomicU64::new(0),
            latency_ms_max: AtomicU64::new(0),
            in_flight: AtomicU64::new(0),
            routes: Mutex::new(BTreeMap::new()),
        }
    }

    fn record(&self, route: &str, status: u16, elapsed_ms: u64) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
        if status >= 400 {
            self.errors_total.fetch_add(1, Ordering::Relaxed);
        }
        self.latency_ms_total
            .fetch_add(elapsed_ms, Ordering::Relaxed);
        self.latency_ms_max.fetch_max(elapsed_ms, Ordering::Relaxed);

        let mut routes = self.routes.lock().unwrap_or_else(|e| e.into_inner());
        let entry = routes.entry(route.to_string()).or_default();
        entry.requests += 1;
        if status >= 400 {
            entry.errors += 1;
        }
        entry.latency_ms_total += elapsed_ms;
        entry.latency_ms_max = entry.latency_ms_max.max(elapsed_ms);
    }

    fn snapshot(&self, served: Option<&ServedInfo>, model_loaded: bool) -> Value {
        let routes: BTreeMap<String, Value> = {
            let routes = self.routes.lock().unwrap_or_else(|e| e.into_inner());
            routes
                .iter()
                .map(|(route, m)| {
                    let avg = if m.requests > 0 {
                        m.latency_ms_total as f64 / m.requests as f64
                    } else {
                        0.0
                    };
                    (
                        route.clone(),
                        json!({
                            "requests": m.requests,
                            "errors": m.errors,
                            "latency_ms_total": m.latency_ms_total,
                            "avg_latency_ms": avg,
                            "max_latency_ms": m.latency_ms_max,
                        }),
                    )
                })
                .collect()
        };
        let requests = self.requests_total.load(Ordering::Relaxed);
        let latency_total = self.latency_ms_total.load(Ordering::Relaxed);
        json!({
            "timestamp": unix_timestamp(),
            "uptime_seconds": unix_timestamp().saturating_sub(self.started_at),
            "requests_total": requests,
            "errors_total": self.errors_total.load(Ordering::Relaxed),
            "in_flight": self.in_flight.load(Ordering::Relaxed),
            "predictions_total": self.predictions_total.load(Ordering::Relaxed),
            "latency_ms": {
                "total": latency_total,
                "avg": if requests > 0 { latency_total as f64 / requests as f64 } else { 0.0 },
                "max": self.latency_ms_max.load(Ordering::Relaxed),
            },
            "routes": routes,
            "model": {
                "loaded": model_loaded,
                "served": served,
            }
        })
    }
}

struct Inner {
    checkpoint: RwLock<Option<Arc<Checkpoint>>>,
    served: RwLock<Option<ServedInfo>>,
    metrics: Metrics,
}

#[derive(Clone)]
pub struct AppState {
    pub root: PathBuf,
    pub checkpoint_path: PathBuf,
    pub registry_dir: PathBuf,
    pub api_key: Option<String>,
    inner: Arc<Inner>,
}

impl AppState {
    /// State rooted at the current directory, loading `checkpoint_path` if it exists.
    pub fn load(checkpoint_path: impl Into<PathBuf>) -> Self {
        let checkpoint_path = checkpoint_path.into();
        let checkpoint = if checkpoint_path.exists() {
            Checkpoint::load(&checkpoint_path).ok()
        } else {
            None
        };
        Self::from_checkpoint(checkpoint_path, checkpoint)
    }

    /// State with an explicit checkpoint (used by tests).
    pub fn from_checkpoint(
        checkpoint_path: impl Into<PathBuf>,
        checkpoint: Option<Checkpoint>,
    ) -> Self {
        let checkpoint_path = checkpoint_path.into();
        let served = checkpoint.as_ref().map(|cp| ServedInfo {
            source: "checkpoint",
            checkpoint: checkpoint_path.display().to_string(),
            model_type: cp.model_type().to_string(),
            n_features: cp.model.n_features(),
            n_classes: cp.model.n_classes(),
            model_name: None,
            version: None,
            loaded_at: unix_timestamp(),
        });
        Self {
            root: PathBuf::from("."),
            checkpoint_path,
            registry_dir: PathBuf::from("models/registry"),
            api_key: None,
            inner: Arc::new(Inner {
                checkpoint: RwLock::new(checkpoint.map(Arc::new)),
                served: RwLock::new(served),
                metrics: Metrics::new(),
            }),
        }
    }

    /// Build state from environment variables:
    /// `HANA_ROOT`, `MODEL_PATH`, `HANA_REGISTRY_DIR`, `HANA_API_KEY`.
    pub fn from_env() -> Self {
        let root = env::var("HANA_ROOT")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("."));
        let checkpoint_path = env::var("MODEL_PATH")
            .map(PathBuf::from)
            .unwrap_or_else(|_| root.join("models").join("checkpoints").join("best.json"));
        let registry_dir = env::var("HANA_REGISTRY_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| root.join("models").join("registry"));
        let api_key = env::var("HANA_API_KEY")
            .ok()
            .filter(|key| !key.trim().is_empty());
        Self::load(checkpoint_path)
            .with_root(root)
            .with_registry_dir(registry_dir)
            .with_api_key(api_key)
    }

    pub fn with_root(mut self, root: impl Into<PathBuf>) -> Self {
        let root = root.into();
        let default_registry = self.registry_dir == Path::new("models/registry");
        self.root = root;
        if default_registry {
            self.registry_dir = self.root.join("models").join("registry");
        }
        self
    }

    pub fn with_registry_dir(mut self, registry_dir: impl Into<PathBuf>) -> Self {
        self.registry_dir = registry_dir.into();
        self
    }

    pub fn with_api_key(mut self, api_key: Option<String>) -> Self {
        self.api_key = api_key;
        self
    }

    pub fn model_loaded(&self) -> bool {
        self.inner
            .checkpoint
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    pub fn current_checkpoint(&self) -> Option<Arc<Checkpoint>> {
        self.inner
            .checkpoint
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn served_info(&self) -> Option<ServedInfo> {
        self.inner
            .served
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn metrics_snapshot(&self) -> Value {
        let served = self.served_info();
        self.inner
            .metrics
            .snapshot(served.as_ref(), self.model_loaded())
    }

    fn registry(&self) -> ModelRegistry {
        ModelRegistry::new(&self.registry_dir)
    }

    /// Replace the served model and record where it came from.
    fn install_checkpoint(&self, checkpoint: Checkpoint, info: ServedInfo) {
        *self
            .inner
            .checkpoint
            .write()
            .unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(checkpoint));
        *self.inner.served.write().unwrap_or_else(|e| e.into_inner()) = Some(info);
    }

    fn registry_served_info(
        &self,
        name: &str,
        version: u32,
        checkpoint: &Checkpoint,
        path: &Path,
    ) -> ServedInfo {
        ServedInfo {
            source: "registry",
            checkpoint: path.display().to_string(),
            model_type: checkpoint.model_type().to_string(),
            n_features: checkpoint.model.n_features(),
            n_classes: checkpoint.model.n_classes(),
            model_name: Some(name.to_string()),
            version: Some(version),
            loaded_at: unix_timestamp(),
        }
    }

    fn add_predictions(&self, count: u64) {
        self.inner
            .metrics
            .predictions_total
            .fetch_add(count, Ordering::Relaxed);
    }

    fn resolve_root_path(&self, path: &Path) -> PathBuf {
        if path.is_absolute() {
            path.to_path_buf()
        } else {
            self.root.join(path)
        }
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b) {
        diff |= x ^ y;
    }
    diff == 0
}

impl AppState {
    fn authorize(&self, headers: &HeaderMap) -> Result<(), ApiError> {
        let Some(expected) = self.api_key.as_deref() else {
            return Ok(());
        };
        let provided = headers
            .get("x-api-key")
            .and_then(|value| value.to_str().ok())
            .or_else(|| {
                headers
                    .get(header::AUTHORIZATION)
                    .and_then(|value| value.to_str().ok())
                    .and_then(|value| {
                        value
                            .strip_prefix("Bearer ")
                            .or_else(|| value.strip_prefix("bearer "))
                    })
            });
        match provided {
            Some(key) if constant_time_eq(key.as_bytes(), expected.as_bytes()) => Ok(()),
            Some(_) => Err(ApiError::new(StatusCode::UNAUTHORIZED, "Invalid API key")),
            None => Err(ApiError::new(
                StatusCode::UNAUTHORIZED,
                "Missing API key: send x-api-key header or Authorization: Bearer <key>",
            )),
        }
    }
}

async fn auth_middleware(
    State(state): State<AppState>,
    request: Request,
    next: Next,
) -> Result<Response, ApiError> {
    state.authorize(request.headers())?;
    Ok(next.run(request).await)
}

/// Collapse dynamic segments so metrics do not grow with model names.
fn route_key(path: &str) -> String {
    let parts: Vec<&str> = path
        .trim_matches('/')
        .split('/')
        .filter(|p| !p.is_empty())
        .collect();
    if parts.is_empty() {
        return "/".to_string();
    }
    if parts[0] == "models" && parts.len() == 3 {
        return format!("/models/{{name}}/{}", parts[2]);
    }
    if parts[0] == "api" && parts.len() == 3 && parts[1] == "experiments" {
        return "/api/experiments/{name}".to_string();
    }
    if parts[0] == "assets" {
        return "/assets/*".to_string();
    }
    format!("/{}", parts.join("/"))
}

async fn access_log_and_metrics(
    State(state): State<AppState>,
    request: Request,
    next: Next,
) -> Response {
    let method = request.method().clone();
    let path = request.uri().path().to_string();
    let started = Instant::now();
    state
        .inner
        .metrics
        .in_flight
        .fetch_add(1, Ordering::Relaxed);
    let response = next.run(request).await;
    state
        .inner
        .metrics
        .in_flight
        .fetch_sub(1, Ordering::Relaxed);
    let elapsed = started.elapsed();
    let status = response.status().as_u16();
    let elapsed_ms = elapsed.as_millis() as u64;
    state
        .inner
        .metrics
        .record(&route_key(&path), status, elapsed_ms);
    println!(
        "[hana-api] {} {} -> {} ({:.1} ms)",
        method,
        path,
        status,
        elapsed.as_secs_f64() * 1000.0
    );
    response
}

// ---------------------------------------------------------------------------
// Router
// ---------------------------------------------------------------------------

pub fn build_router(state: AppState) -> Router {
    let protected = Router::new()
        .route("/predict", post(predict))
        .route("/predict/batch", post(predict_batch))
        .route("/metrics", get(metrics_handler))
        .route("/models", get(list_models).post(register_model))
        .route("/models/{name}/activate", post(activate_model))
        .route("/models/{name}/rollback", post(rollback_model))
        .route("/api/overview", get(api_overview))
        .route("/api/datasets", get(api_datasets))
        .route(
            "/api/data/assets",
            get(list_data_assets)
                .post(upload_data_asset)
                .layer(DefaultBodyLimit::max(MAX_ASSET_UPLOAD_BYTES)),
        )
        .route(
            "/api/datasets/upload",
            post(upload_dataset).layer(DefaultBodyLimit::max(MAX_DATASET_UPLOAD_BYTES)),
        )
        .route("/api/datasets/quality", get(api_quality))
        .route("/api/models", get(api_models))
        .route(
            "/api/model-specs",
            get(list_model_specs).post(create_model_spec),
        )
        .route("/api/training", get(api_training))
        .route("/api/training/status", get(api_training_status))
        .route("/api/training/run", post(run_dataset_training))
        .route("/api/language", get(api_language_status))
        .route(
            "/api/language/train",
            post(api_language_train).layer(DefaultBodyLimit::max(MAX_LANGUAGE_CORPUS_BYTES)),
        )
        .route("/api/language/generate", post(api_language_generate))
        .route(
            "/api/language/transformer/train",
            post(api_language_transformer_train)
                .layer(DefaultBodyLimit::max(MAX_LANGUAGE_CORPUS_BYTES)),
        )
        .route(
            "/api/language/transformer/generate",
            post(api_language_transformer_generate),
        )
        .route("/api/evaluation", get(api_evaluation))
        .route("/api/evaluation/run", post(run_dataset_evaluation))
        .route("/api/experiments", get(api_experiments))
        .route("/api/experiments/{name}", get(api_experiment))
        .route("/api/config", get(api_config))
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            auth_middleware,
        ));

    let public = Router::new()
        .route("/health", get(health))
        .route("/", get(index))
        .route("/assets/app.js", get(app_js))
        .route("/assets/style.css", get(style_css));

    Router::new()
        .merge(public)
        .merge(protected)
        .layer(middleware::from_fn_with_state(
            state.clone(),
            access_log_and_metrics,
        ))
        .with_state(state)
}

// ---------------------------------------------------------------------------
// Errors and small helpers
// ---------------------------------------------------------------------------

struct ApiError {
    status: StatusCode,
    detail: String,
}

impl ApiError {
    fn new(status: StatusCode, detail: impl Into<String>) -> Self {
        Self {
            status,
            detail: detail.into(),
        }
    }

    fn bad_request(error: impl std::fmt::Display) -> Self {
        Self::new(StatusCode::BAD_REQUEST, error.to_string())
    }

    fn internal(error: impl std::fmt::Display) -> Self {
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, error.to_string())
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(json!({ "detail": self.detail }))).into_response()
    }
}

fn read_json_opt(path: &Path) -> Option<Value> {
    let text = fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

fn read_text_opt(path: &Path) -> Option<String> {
    fs::read_to_string(path).ok()
}

fn checkpoint_summary(checkpoint: &Checkpoint) -> Value {
    json!({
        "model_type": checkpoint.model_type(),
        "n_features": checkpoint.model.n_features(),
        "n_classes": checkpoint.model.n_classes(),
        "metadata": checkpoint.metadata,
    })
}

// ---------------------------------------------------------------------------
// Serving routes
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize)]
struct HealthResponse {
    status: &'static str,
    model_loaded: bool,
    checkpoint: String,
    model_type: Option<String>,
    n_features: Option<usize>,
    n_classes: Option<usize>,
    served: Option<ServedInfo>,
}

async fn health(State(state): State<AppState>) -> Json<HealthResponse> {
    let served = state.served_info();
    Json(HealthResponse {
        status: "ok",
        model_loaded: state.model_loaded(),
        checkpoint: state.checkpoint_path.display().to_string(),
        model_type: served.as_ref().map(|info| info.model_type.clone()),
        n_features: served.as_ref().map(|info| info.n_features),
        n_classes: served.as_ref().map(|info| info.n_classes),
        served,
    })
}

#[derive(Debug, Deserialize)]
struct PredictRequest {
    features: Vec<Vec<f64>>,
}

#[derive(Debug, Serialize)]
struct PredictResponse {
    predictions: Vec<usize>,
    probabilities: Vec<Vec<f64>>,
}

fn predict_with_limit(
    state: &AppState,
    payload: PredictRequest,
    max_rows: usize,
) -> Result<Json<PredictResponse>, ApiError> {
    let checkpoint = state.current_checkpoint().ok_or_else(|| {
        ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            format!(
                "Model checkpoint not loaded: {}",
                state.checkpoint_path.display()
            ),
        )
    })?;
    if payload.features.is_empty() {
        return Err(ApiError::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "features must contain at least 1 row",
        ));
    }
    if payload.features.len() > max_rows {
        return Err(ApiError::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            format!("features must contain at most {max_rows} rows"),
        ));
    }
    let n_features = checkpoint.model.n_features();
    if payload.features.iter().any(|row| row.len() != n_features) {
        return Err(ApiError::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            format!("Expected {n_features} features per row"),
        ));
    }

    let rows = payload.features.len();
    let flat: Vec<f64> = payload.features.into_iter().flatten().collect();
    if flat.iter().any(|value| !value.is_finite()) {
        return Err(ApiError::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "Features must be finite numbers",
        ));
    }
    let x = Array2::from_shape_vec((rows, n_features), flat)
        .map_err(|_| ApiError::new(StatusCode::UNPROCESSABLE_ENTITY, "Invalid feature matrix"))?;
    let probs = checkpoint
        .predict_proba(x.view())
        .map_err(|error| ApiError::new(StatusCode::UNPROCESSABLE_ENTITY, error.to_string()))?;
    let predictions: Vec<usize> = probs.rows().into_iter().map(argmax).collect();
    let probabilities: Vec<Vec<f64>> = probs.rows().into_iter().map(|row| row.to_vec()).collect();
    state.add_predictions(rows as u64);
    Ok(Json(PredictResponse {
        predictions,
        probabilities,
    }))
}

async fn predict(
    State(state): State<AppState>,
    Json(payload): Json<PredictRequest>,
) -> Result<Json<PredictResponse>, ApiError> {
    predict_with_limit(&state, payload, MAX_ROWS)
}

async fn predict_batch(
    State(state): State<AppState>,
    Json(payload): Json<PredictRequest>,
) -> Result<Json<PredictResponse>, ApiError> {
    predict_with_limit(&state, payload, MAX_BATCH_ROWS)
}

async fn metrics_handler(State(state): State<AppState>) -> Json<Value> {
    Json(state.metrics_snapshot())
}

// ---------------------------------------------------------------------------
// Model registry routes
// ---------------------------------------------------------------------------

fn registry_error(error: anyhow::Error) -> ApiError {
    let message = format!("{error:#}");
    if message.contains("not registered") || message.contains("has no version") {
        ApiError::new(StatusCode::NOT_FOUND, message)
    } else {
        ApiError::bad_request(message)
    }
}

fn registry_models_json(registry: &ModelRegistry) -> Result<Vec<Value>, ApiError> {
    let names = registry.list_names().map_err(|e| ApiError::internal(e))?;
    let mut models = Vec::with_capacity(names.len());
    for name in names {
        let manifest = registry
            .manifest(&name)
            .map_err(|e| ApiError::internal(e))?;
        models.push(json!({
            "name": manifest.name,
            "active_version": manifest.active_version,
            "versions": manifest.versions,
        }));
    }
    Ok(models)
}

async fn list_models(State(state): State<AppState>) -> Result<Json<Value>, ApiError> {
    let registry = state.registry();
    let models = registry_models_json(&registry)?;
    Ok(Json(json!({
        "registry_dir": state.registry_dir.display().to_string(),
        "served": state.served_info(),
        "models": models,
    })))
}

#[derive(Debug, Deserialize)]
struct RegisterModelRequest {
    name: String,
    checkpoint: Option<String>,
    #[serde(default)]
    dataset_version: Option<String>,
    /// Load the new version immediately (default true).
    #[serde(default)]
    serve: Option<bool>,
}

async fn register_model(
    State(state): State<AppState>,
    Json(payload): Json<RegisterModelRequest>,
) -> Result<Json<Value>, ApiError> {
    let registry = state.registry();
    let checkpoint_path = match payload.checkpoint.as_deref() {
        Some(path) => state.resolve_root_path(Path::new(path)),
        None => state.checkpoint_path.clone(),
    };
    let info = registry
        .register_file(&payload.name, &checkpoint_path, payload.dataset_version)
        .map_err(registry_error)?;
    let mut served = state.served_info();
    if payload.serve.unwrap_or(true) {
        let resolved = registry
            .resolve(&payload.name, Some(info.version))
            .map_err(registry_error)?;
        let checkpoint = Checkpoint::load(&resolved).map_err(registry_error)?;
        let served_info =
            state.registry_served_info(&payload.name, info.version, &checkpoint, &resolved);
        state.install_checkpoint(checkpoint, served_info.clone());
        served = Some(served_info);
    }
    Ok(Json(json!({
        "registered": info,
        "registry_dir": state.registry_dir.display().to_string(),
        "served": served,
    })))
}

#[derive(Debug, Deserialize)]
struct ActivateModelRequest {
    version: u32,
}

async fn activate_model(
    State(state): State<AppState>,
    AxumPath(name): AxumPath<String>,
    Json(payload): Json<ActivateModelRequest>,
) -> Result<Json<Value>, ApiError> {
    let registry = state.registry();
    let info = registry
        .activate(&name, payload.version)
        .map_err(registry_error)?;
    let resolved = registry
        .resolve(&name, Some(info.version))
        .map_err(registry_error)?;
    let checkpoint = Checkpoint::load(&resolved).map_err(registry_error)?;
    let served_info = state.registry_served_info(&name, info.version, &checkpoint, &resolved);
    state.install_checkpoint(checkpoint, served_info.clone());
    Ok(Json(json!({
        "activated": info,
        "served": served_info,
    })))
}

async fn rollback_model(
    State(state): State<AppState>,
    AxumPath(name): AxumPath<String>,
) -> Result<Json<Value>, ApiError> {
    let registry = state.registry();
    let info = registry.rollback(&name).map_err(registry_error)?;
    let resolved = registry
        .resolve(&name, Some(info.version))
        .map_err(registry_error)?;
    let checkpoint = Checkpoint::load(&resolved).map_err(registry_error)?;
    let served_info = state.registry_served_info(&name, info.version, &checkpoint, &resolved);
    state.install_checkpoint(checkpoint, served_info.clone());
    Ok(Json(json!({
        "rolled_back_to": info,
        "served": served_info,
    })))
}

// ---------------------------------------------------------------------------
// Dashboard data routes
// ---------------------------------------------------------------------------

fn current_processed_path(state: &AppState, rel: &str) -> PathBuf {
    state.root.join("data").join("processed").join(rel)
}

fn report_path(state: &AppState, file: &str) -> PathBuf {
    state.root.join("reports").join("metrics").join(file)
}

async fn api_overview(State(state): State<AppState>) -> Json<Value> {
    let processed_dir = state.root.join("data").join("processed");
    let manifest = read_json_opt(&processed_dir.join("manifest.json"));
    let versions = list_versions(&processed_dir)
        .map(|list| list.len())
        .unwrap_or(0);
    let quality = read_json_opt(&processed_dir.join("quality_report.json"));
    let train = read_json_opt(&report_path(&state, "train_metrics.json"));
    let test = read_json_opt(&report_path(&state, "test_metrics.json"));
    let tuning = read_json_opt(&report_path(&state, "tuning.json"));
    let cv = read_json_opt(&report_path(&state, "cv.json"));
    let compare = read_json_opt(&report_path(&state, "compare.json"));

    let experiments = list_report_files(&state);
    let registry = state.registry();
    let models = registry_models_json(&registry).unwrap_or_default();

    Json(json!({
        "served": state.served_info(),
        "model_loaded": state.model_loaded(),
        "registry_dir": state.registry_dir.display().to_string(),
        "registry_models": models.len(),
        "dataset": {
            "processed_dir": processed_dir.display().to_string(),
            "current": manifest,
            "versions_count": versions,
            "quality": quality.map(|q| json!({
                "n_rows": q["n_rows"],
                "n_features": q["n_features"],
                "missing_total": q["missing_total"],
                "duplicate_rows": q["duplicate_rows"],
                "outlier_total": q["outlier_total"],
                "class_counts": q["class_counts"],
                "constant_columns": q["constant_columns"],
            })),
        },
        "training": train.map(|t| json!({
            "model_type": t["model_type"],
            "best_epoch": t["best_epoch"],
            "epochs_run": t["epochs_run"],
            "val_loss": t["val_loss"],
            "val_accuracy": t["val_accuracy"],
            "early_stopped": t["early_stopped"],
            "dataset_version": t["dataset_version"],
            "n_epochs": t["history"].as_array().map(|h| h.len()).unwrap_or(0),
        })),
        "evaluation": test.map(|t| json!({
            "model_type": t["model_type"],
            "split": t["split"],
            "n_samples": t["n_samples"],
            "loss": t["loss"],
            "accuracy": t["accuracy"],
            "roc_auc_macro": t["roc_auc_macro"],
            "pr_auc_macro": t["pr_auc_macro"],
        })),
        "extras": {
            "has_tuning": tuning.is_some(),
            "has_cv": cv.is_some(),
            "has_compare": compare.is_some(),
            "experiments_count": experiments.len(),
        },
        "metrics": state.metrics_snapshot(),
        "config": read_json_opt(&state.root.join("configs").join("train.json")),
    }))
}

async fn api_datasets(State(state): State<AppState>) -> Json<Value> {
    let processed_dir = state.root.join("data").join("processed");
    let current = read_json_opt(&processed_dir.join("manifest.json"));
    let versions = list_versions(&processed_dir).unwrap_or_default();
    let quality = read_json_opt(&processed_dir.join("quality_report.json"));
    let workspaces_dir = state.root.join("data").join("workspaces");
    let mut uploaded_datasets = Vec::new();
    if let Ok(entries) = fs::read_dir(&workspaces_dir) {
        for entry in entries.flatten() {
            let workspace = entry.path();
            if !entry.file_type().map(|kind| kind.is_dir()).unwrap_or(false) {
                continue;
            }
            let Some(dataset_id) = entry.file_name().to_str().map(str::to_string) else {
                continue;
            };
            if !valid_dataset_id(&dataset_id) {
                continue;
            }
            let dataset_processed = workspace.join("processed");
            let Some(manifest) = read_json_opt(&dataset_processed.join("manifest.json")) else {
                continue;
            };
            let source = read_json_opt(&workspace.join("source.json")).unwrap_or(Value::Null);
            let dataset_quality = read_json_opt(&dataset_processed.join("quality_report.json"));
            uploaded_datasets.push(json!({
                "dataset_id": dataset_id,
                "source_filename": source["source_filename"].as_str().unwrap_or(&dataset_id),
                "version": manifest["version"],
                "created_at": manifest["created_at"],
                "format": manifest["format"],
                "n_rows_raw": manifest["n_rows_raw"],
                "n_rows_used": manifest["n_rows_used"],
                "n_features": manifest["n_features"],
                "n_classes": manifest["n_classes"],
                "train": manifest["train"],
                "val": manifest["val"],
                "test": manifest["test"],
                "quality": dataset_quality.map(|report| json!({
                    "missing_total": report["missing_total"],
                    "duplicate_rows": report["duplicate_rows"],
                    "outlier_total": report["outlier_total"],
                    "class_counts": report["class_counts"],
                })),
            }));
        }
    }
    uploaded_datasets.sort_by(|a, b| {
        b["created_at"]
            .as_u64()
            .unwrap_or(0)
            .cmp(&a["created_at"].as_u64().unwrap_or(0))
    });
    let splits: Vec<Value> = ["train.json", "val.json", "test.json"]
        .iter()
        .map(|name| {
            json!({
                "name": name.trim_end_matches(".json"),
                "file": processed_dir.join(name).display().to_string(),
                "exists": processed_dir.join(name).exists(),
            })
        })
        .collect();
    Json(json!({
        "processed_dir": processed_dir.display().to_string(),
        "current": current,
        "versions": versions,
        "quality": quality,
        "uploaded_datasets": uploaded_datasets,
        "raw_path": current.as_ref().and_then(|m| m["raw_file"].as_str()).map(|s| s.to_string()),
        "splits": splits,
    }))
}

#[derive(Debug, Deserialize)]
struct DataAssetQuery {
    filename: String,
    modality: String,
}

fn allowed_asset_extension(modality: &str, extension: &str) -> bool {
    let ext = extension.to_ascii_lowercase();
    match modality {
        "image" => matches!(
            ext.as_str(),
            "png" | "jpg" | "jpeg" | "webp" | "bmp" | "gif" | "tif" | "tiff"
        ),
        "text" => matches!(ext.as_str(), "txt" | "md" | "json" | "jsonl"),
        "audio" => matches!(ext.as_str(), "wav" | "mp3" | "flac" | "ogg" | "m4a"),
        "video" => matches!(ext.as_str(), "mp4" | "mov" | "mkv" | "webm" | "avi"),
        _ => false,
    }
}

async fn upload_data_asset(
    State(state): State<AppState>,
    Query(query): Query<DataAssetQuery>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let filename = Path::new(&query.filename);
    let extension = filename.extension().and_then(|v| v.to_str()).unwrap_or("");
    if !allowed_asset_extension(&query.modality, extension) {
        return Err(ApiError::bad_request(
            "Unsupported modality or file extension",
        ));
    }
    if body.is_empty() {
        return Err(ApiError::bad_request("Uploaded file is empty"));
    }
    if body.len() > MAX_ASSET_UPLOAD_BYTES {
        return Err(ApiError::bad_request("File exceeds 100 MiB limit"));
    }
    let root = fs::canonicalize(&state.root).map_err(ApiError::internal)?;
    let id = format!(
        "asset-{}-{}",
        unix_timestamp(),
        NEXT_ASSET_ID.fetch_add(1, Ordering::Relaxed)
    );
    let dir = root
        .join("data")
        .join("raw")
        .join(&query.modality)
        .join("uploads");
    fs::create_dir_all(&dir).map_err(ApiError::internal)?;
    let ext = extension.to_ascii_lowercase();
    let file_path = dir.join(format!("{id}.{ext}"));
    fs::write(&file_path, &body).map_err(ApiError::internal)?;
    let metadata = json!({
        "asset_id": id,
        "source_filename": filename.file_name().and_then(|v| v.to_str()).unwrap_or("upload"),
        "modality": query.modality,
        "size_bytes": body.len(),
        "stored_file": file_path.strip_prefix(&root).unwrap_or(&file_path).display().to_string(),
        "status": "stored_unprocessed",
        "training_ready": false,
        "created_at": unix_timestamp()
    });
    let meta_path = dir.join(format!("{id}.json"));
    fs::write(
        meta_path,
        serde_json::to_vec_pretty(&metadata).map_err(ApiError::internal)?,
    )
    .map_err(ApiError::internal)?;
    Ok(Json(metadata))
}

async fn list_data_assets(State(state): State<AppState>) -> Json<Value> {
    let mut assets = Vec::new();
    for modality in ["image", "text", "audio", "video"] {
        let dir = state
            .root
            .join("data")
            .join("raw")
            .join(modality)
            .join("uploads");
        if let Ok(entries) = fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|v| v.to_str()) != Some("json") {
                    continue;
                }
                if let Some(value) = read_json_opt(&path) {
                    assets.push(value);
                }
            }
        }
    }
    assets.sort_by_key(|item| item["created_at"].as_u64().unwrap_or(0));
    Json(json!({ "assets": assets, "count": assets.len() }))
}

#[derive(Debug, Deserialize)]
struct UploadDatasetQuery {
    filename: String,
    n_features: usize,
    n_classes: usize,
    #[serde(default)]
    val_size: Option<f64>,
    #[serde(default)]
    test_size: Option<f64>,
}

fn valid_dataset_id(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 80
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_')
}

fn dataset_workspace(root: &Path, dataset_id: &str) -> Result<PathBuf, ApiError> {
    if !valid_dataset_id(dataset_id) {
        return Err(ApiError::bad_request("Invalid dataset id"));
    }
    Ok(root.join("data").join("workspaces").join(dataset_id))
}

/// Accept a bounded CSV upload and prepare an isolated dataset workspace.
/// The upload is stored under a generated id; the client filename is never used as a path.
async fn upload_dataset(
    State(state): State<AppState>,
    Query(query): Query<UploadDatasetQuery>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    if !query.filename.to_ascii_lowercase().ends_with(".csv") {
        return Err(ApiError::bad_request(
            "Only .csv tabular uploads are supported currently",
        ));
    }
    if body.is_empty() {
        return Err(ApiError::bad_request("Uploaded CSV is empty"));
    }
    if query.n_features == 0 || query.n_features > 512 {
        return Err(ApiError::bad_request(
            "n_features must be between 1 and 512",
        ));
    }
    if query.n_classes < 2 || query.n_classes > 100 {
        return Err(ApiError::bad_request("n_classes must be between 2 and 100"));
    }

    let root = fs::canonicalize(&state.root).map_err(ApiError::internal)?;
    let config_path = root.join("configs").join("train.json");
    let (mut config, root) = resolve_config(&config_path).map_err(ApiError::internal)?;
    let dataset_id = format!(
        "ds-{}-{}",
        unix_timestamp(),
        NEXT_DATASET_ID.fetch_add(1, Ordering::Relaxed)
    );
    let raw_relative = PathBuf::from("data")
        .join("raw")
        .join("tabular")
        .join("none")
        .join("general")
        .join("uploads")
        .join(format!("{dataset_id}.csv"));
    let raw_path = root.join(&raw_relative);
    if let Some(parent) = raw_path.parent() {
        fs::create_dir_all(parent).map_err(ApiError::internal)?;
    }
    fs::write(&raw_path, &body).map_err(ApiError::internal)?;

    let workspace = dataset_workspace(&root, &dataset_id)?;
    config.data.raw_path = raw_relative;
    config.data.n_features = query.n_features;
    config.data.n_classes = query.n_classes;
    config.data.val_size = query.val_size.unwrap_or(config.data.val_size);
    config.data.test_size = query.test_size.unwrap_or(config.data.test_size);
    config.data.processed_dir = workspace
        .join("processed")
        .strip_prefix(&root)
        .map_err(ApiError::internal)?
        .to_path_buf();
    config.output.checkpoint = PathBuf::from("models")
        .join("experiments")
        .join(&dataset_id)
        .join("best.json");
    config.output.train_metrics = PathBuf::from("reports")
        .join("experiments")
        .join(&dataset_id)
        .join("train_metrics.json");
    config.validate().map_err(ApiError::bad_request)?;

    let prepared = tokio::task::spawn_blocking(move || prepare_data(&config, &root))
        .await
        .map_err(ApiError::internal)?
        .map_err(|error| ApiError::new(StatusCode::UNPROCESSABLE_ENTITY, error.to_string()))?;

    let source_metadata = json!({
        "dataset_id": dataset_id.clone(),
        "source_filename": query.filename.clone(),
        "created_at": prepared.manifest.created_at,
    });
    fs::write(
        workspace.join("source.json"),
        serde_json::to_vec_pretty(&source_metadata).map_err(ApiError::internal)?,
    )
    .map_err(ApiError::internal)?;

    Ok(Json(json!({
        "dataset_id": dataset_id,
        "source_filename": query.filename,
        "raw_file": raw_path.display().to_string(),
        "processed_dir": prepared.processed_dir.display().to_string(),
        "version": prepared.version,
        "counts": prepared.counts,
        "manifest": prepared.manifest,
        "quality": prepared.quality,
        "training_ready": true,
    })))
}

#[derive(Debug, Deserialize)]
struct RunDatasetTrainingRequest {
    dataset_id: String,
    #[serde(default)]
    model_kind: Option<String>,
    #[serde(default)]
    model_name: Option<String>,
    #[serde(default)]
    epochs: Option<usize>,
    #[serde(default)]
    learning_rate: Option<f64>,
    #[serde(default)]
    batch_size: Option<usize>,
    #[serde(default)]
    seed: Option<u64>,
}

/// Train against the selected isolated workspace without replacing the default checkpoint.
async fn run_dataset_training(
    State(state): State<AppState>,
    Json(payload): Json<RunDatasetTrainingRequest>,
) -> Result<Json<Value>, ApiError> {
    let training_guard = TrainingGuard::acquire()?;
    let root = fs::canonicalize(&state.root).map_err(ApiError::internal)?;
    let workspace = dataset_workspace(&root, &payload.dataset_id)?;
    let processed_dir = workspace.join("processed");
    let manifest = read_json_opt(&processed_dir.join("manifest.json")).ok_or_else(|| {
        ApiError::new(
            StatusCode::NOT_FOUND,
            "Prepared dataset not found; upload and prepare it first",
        )
    })?;

    let config_path = root.join("configs").join("train.json");
    let (mut config, root) = resolve_config(&config_path).map_err(ApiError::internal)?;
    config.data.n_features = manifest["n_features"]
        .as_u64()
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| ApiError::internal("Dataset manifest has invalid n_features"))?;
    config.data.n_classes = manifest["n_classes"]
        .as_u64()
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| ApiError::internal("Dataset manifest has invalid n_classes"))?;
    config.data.n_samples = manifest["n_rows_raw"]
        .as_u64()
        .and_then(|value| usize::try_from(value).ok())
        .filter(|value| *value > 0)
        .ok_or_else(|| ApiError::internal("Dataset manifest has invalid row count"))?;
    config.data.processed_dir = processed_dir
        .strip_prefix(&root)
        .map_err(ApiError::internal)?
        .to_path_buf();
    config.output.checkpoint = PathBuf::from("models")
        .join("experiments")
        .join(&payload.dataset_id)
        .join("best.json");
    config.output.train_metrics = PathBuf::from("reports")
        .join("experiments")
        .join(&payload.dataset_id)
        .join("train_metrics.json");
    if let Some(kind) = payload.model_kind.as_deref() {
        config.model.kind = ModelKind::from_str(kind).map_err(ApiError::bad_request)?;
    }
    if let Some(value) = payload.epochs {
        config.training.epochs = value;
    }
    if let Some(value) = payload.learning_rate {
        config.training.learning_rate = value;
    }
    if let Some(value) = payload.batch_size {
        config.training.batch_size = value;
    }
    if let Some(value) = payload.seed {
        config.seed = value;
    }
    config.validate().map_err(ApiError::bad_request)?;

    let training_root = root.clone();
    let output = tokio::task::spawn_blocking(move || {
        // Keep the process-wide guard inside the blocking task: dropping the HTTP
        // request future must not permit a second job while this one is still running.
        let _training_guard = training_guard;
        train_model(&config, &training_root)
    })
    .await
    .map_err(ApiError::internal)?
    .map_err(|error| ApiError::new(StatusCode::UNPROCESSABLE_ENTITY, error.to_string()))?;

    let registered = if let Some(name) = payload
        .model_name
        .as_deref()
        .filter(|name| !name.trim().is_empty())
    {
        Some(
            state
                .registry()
                .register_file(
                    name,
                    &output.checkpoint_path,
                    Some(manifest["version"].as_str().unwrap_or("").to_string()),
                )
                .map_err(registry_error)?,
        )
    } else {
        None
    };
    let experiment_id = format!(
        "run-{}-{}",
        unix_timestamp(),
        NEXT_EXPERIMENT_ID.fetch_add(1, Ordering::Relaxed)
    );
    let experiment_path = root
        .join("reports")
        .join("metrics")
        .join(format!("{experiment_id}.json"));
    if let Some(parent) = experiment_path.parent() {
        fs::create_dir_all(parent).map_err(ApiError::internal)?;
    }
    let experiment = json!({
        "experiment_id": experiment_id,
        "dataset_id": payload.dataset_id,
        "dataset_version": manifest["version"],
        "model_type": output.report.model_type,
        "checkpoint": output.checkpoint_path.display().to_string(),
        "created_at": unix_timestamp(),
        "status": "trained",
        "training": output.report,
        "evaluation": null,
    });
    fs::write(
        &experiment_path,
        serde_json::to_vec_pretty(&experiment).map_err(ApiError::internal)?,
    )
    .map_err(ApiError::internal)?;
    let workspace_run_path = workspace.join("latest_run.json");
    fs::write(
        workspace_run_path,
        serde_json::to_vec_pretty(&json!({ "experiment_id": experiment_id, "report_file": experiment_path.display().to_string() }))
            .map_err(ApiError::internal)?,
    )
    .map_err(ApiError::internal)?;
    Ok(Json(json!({
        "dataset_id": payload.dataset_id,
        "experiment_id": experiment_id,
        "report": output.report,
        "checkpoint": output.checkpoint_path.display().to_string(),
        "registered": registered,
        "served": false,
    })))
}

#[derive(Debug, Deserialize)]
struct RunDatasetEvaluationRequest {
    dataset_id: String,
    #[serde(default)]
    experiment_id: Option<String>,
}

/// Evaluate the dataset-specific trained checkpoint on its held-out test split.
/// This never changes the currently served/default checkpoint.
async fn run_dataset_evaluation(
    State(state): State<AppState>,
    Json(payload): Json<RunDatasetEvaluationRequest>,
) -> Result<Json<Value>, ApiError> {
    let root = fs::canonicalize(&state.root).map_err(ApiError::internal)?;
    let workspace = dataset_workspace(&root, &payload.dataset_id)?;
    let processed_dir = workspace.join("processed");
    let manifest = read_json_opt(&processed_dir.join("manifest.json"))
        .ok_or_else(|| ApiError::new(StatusCode::NOT_FOUND, "Prepared dataset not found"))?;
    let checkpoint_path = root
        .join("models")
        .join("experiments")
        .join(&payload.dataset_id)
        .join("best.json");
    if !checkpoint_path.is_file() {
        return Err(ApiError::new(
            StatusCode::NOT_FOUND,
            "Trained checkpoint not found for this dataset; run training first",
        ));
    }
    let split_path = processed_dir.join("test.json");
    let checkpoint = Checkpoint::load(&checkpoint_path).map_err(ApiError::internal)?;
    let split = load_split(&split_path).map_err(ApiError::internal)?;
    let mut report = evaluate_model(&checkpoint.model, split.x.view(), &split.y)
        .map_err(|error| ApiError::new(StatusCode::UNPROCESSABLE_ENTITY, error.to_string()))?;
    report.model_type = Some(checkpoint.model_type().to_string());
    report.checkpoint = Some(checkpoint_path.display().to_string());
    report.split = Some(split_path.display().to_string());
    let macro_f1 = macro_f1(&report.per_class);
    let output_path = root
        .join("reports")
        .join("experiments")
        .join(&payload.dataset_id)
        .join("test_metrics.json");
    if let Some(parent) = output_path.parent() {
        fs::create_dir_all(parent).map_err(ApiError::internal)?;
    }
    fs::write(
        &output_path,
        serde_json::to_vec_pretty(&report).map_err(ApiError::internal)?,
    )
    .map_err(ApiError::internal)?;
    let run_info = read_json_opt(&workspace.join("latest_run.json"));
    let experiment_id = payload.experiment_id.or_else(|| {
        run_info
            .as_ref()
            .and_then(|v| v["experiment_id"].as_str().map(str::to_string))
    });
    if let Some(experiment_id) = experiment_id.as_deref().filter(|id| valid_report_name(id)) {
        let experiment_path = root
            .join("reports")
            .join("metrics")
            .join(format!("{experiment_id}.json"));
        if let Some(mut experiment) = read_json_opt(&experiment_path) {
            experiment["evaluation"] = serde_json::to_value(&report).map_err(ApiError::internal)?;
            experiment["status"] = json!("evaluated");
            experiment["evaluated_at"] = json!(unix_timestamp());
            fs::write(
                &experiment_path,
                serde_json::to_vec_pretty(&experiment).map_err(ApiError::internal)?,
            )
            .map_err(ApiError::internal)?;
        }
    }
    Ok(Json(json!({
        "dataset_id": payload.dataset_id,
        "experiment_id": experiment_id,
        "dataset_version": manifest["version"],
        "report": report,
        "macro_f1": macro_f1,
        "report_path": output_path.display().to_string(),
        "checkpoint": checkpoint_path.display().to_string(),
        "split": "test",
    })))
}

async fn api_quality(State(state): State<AppState>) -> Result<Json<Value>, ApiError> {
    read_json_opt(&current_processed_path(&state, "quality_report.json"))
        .map(Json)
        .ok_or_else(|| {
            ApiError::new(
                StatusCode::NOT_FOUND,
                "quality_report.json not found; run preprocess first",
            )
        })
}

async fn api_models(State(state): State<AppState>) -> Result<Json<Value>, ApiError> {
    let registry = state.registry();
    let models = registry_models_json(&registry)?;
    let checkpoint = Checkpoint::load(&state.checkpoint_path)
        .ok()
        .map(|cp| checkpoint_summary(&cp));
    Ok(Json(json!({
        "served": state.served_info(),
        "checkpoint_path": state.checkpoint_path.display().to_string(),
        "checkpoint": checkpoint,
        "registry_dir": state.registry_dir.display().to_string(),
        "models": models,
    })))
}

#[derive(Debug, Deserialize)]
struct ModelSpecRequest {
    name: String,
    model_kind: String,
    n_features: usize,
    n_classes: usize,
    epochs: usize,
    learning_rate: f64,
    batch_size: usize,
    seed: u64,
}

fn valid_model_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

async fn create_model_spec(
    State(state): State<AppState>,
    Json(payload): Json<ModelSpecRequest>,
) -> Result<Json<Value>, ApiError> {
    if !valid_model_name(&payload.name) {
        return Err(ApiError::bad_request(
            "Model name must contain 1-64 letters, digits, '-' or '_'",
        ));
    }
    let kind = ModelKind::from_str(&payload.model_kind).map_err(ApiError::bad_request)?;
    if payload.n_features == 0
        || payload.n_features > 512
        || payload.n_classes < 2
        || payload.n_classes > 100
    {
        return Err(ApiError::bad_request(
            "Feature count must be 1-512 and class count 2-100",
        ));
    }
    if payload.epochs == 0
        || payload.epochs > 100_000
        || payload.batch_size == 0
        || payload.batch_size > 1_000_000
        || !payload.learning_rate.is_finite()
        || payload.learning_rate <= 0.0
    {
        return Err(ApiError::bad_request("Invalid training parameters"));
    }
    let dir = state.root.join("configs").join("model_specs");
    fs::create_dir_all(&dir).map_err(ApiError::internal)?;
    let spec = json!({
        "name": payload.name,
        "model_kind": format!("{:?}", kind),
        "model_kind_id": payload.model_kind,
        "n_features": payload.n_features,
        "n_classes": payload.n_classes,
        "training": { "epochs": payload.epochs, "learning_rate": payload.learning_rate, "batch_size": payload.batch_size, "seed": payload.seed },
        "created_at": unix_timestamp(),
        "status": "configuration_only"
    });
    let path = dir.join(format!("{}.json", payload.name));
    if path.exists() {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            format!(
                "Model configuration '{}' already exists; choose another name to preserve it",
                payload.name
            ),
        ));
    }
    fs::write(
        &path,
        serde_json::to_vec_pretty(&spec).map_err(ApiError::internal)?,
    )
    .map_err(ApiError::internal)?;
    Ok(Json(
        json!({ "spec": spec, "file": path.display().to_string() }),
    ))
}

async fn list_model_specs(State(state): State<AppState>) -> Json<Value> {
    let mut specs = Vec::new();
    let dir = state.root.join("configs").join("model_specs");
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|v| v.to_str()) == Some("json") {
                if let Some(spec) = read_json_opt(&path) {
                    specs.push(spec);
                }
            }
        }
    }
    Json(json!({ "specs": specs, "count": specs.len() }))
}

async fn api_training(State(state): State<AppState>) -> Json<Value> {
    let train = read_json_opt(&report_path(&state, "train_metrics.json"));
    let tuning = read_json_opt(&report_path(&state, "tuning.json"));
    Json(json!({
        "train": train,
        "tuning": tuning,
        "train_file": report_path(&state, "train_metrics.json").display().to_string(),
    }))
}

async fn api_training_status() -> Json<Value> {
    let running = TRAINING_IN_PROGRESS.load(Ordering::Acquire) != 0;
    Json(json!({
        "running": running,
        "progress_mode": "stage_only",
        "epoch_streaming": false,
        "message": if running { "Training request is executing; epoch metrics are available after the run completes." } else { "No training request is currently running." }
    }))
}

#[derive(Debug, Deserialize)]
struct LanguageTrainRequest {
    documents: Vec<String>,
    #[serde(default = "default_language_epochs")]
    epochs: usize,
    #[serde(default = "default_language_learning_rate")]
    learning_rate: f64,
    #[serde(default = "default_language_hidden_size")]
    hidden_size: usize,
    #[serde(default = "default_language_max_vocab")]
    max_vocab: usize,
    #[serde(default = "default_language_seed")]
    seed: u64,
}

#[derive(Debug, Deserialize)]
struct TransformerTrainRequest {
    documents: Vec<String>,
    #[serde(default = "default_transformer_epochs")]
    epochs: usize,
    #[serde(default = "default_transformer_learning_rate")]
    learning_rate: f64,
    #[serde(default = "default_transformer_d_model")]
    d_model: usize,
    #[serde(default = "default_transformer_heads")]
    n_heads: usize,
    #[serde(default = "default_transformer_layers")]
    n_layers: usize,
    #[serde(default = "default_transformer_context")]
    max_seq_len: usize,
    #[serde(default = "default_transformer_ff_size")]
    ff_hidden_size: usize,
    #[serde(default = "default_language_max_vocab")]
    max_vocab: usize,
    #[serde(default = "default_language_seed")]
    seed: u64,
}

fn default_transformer_epochs() -> usize {
    10
}
fn default_transformer_learning_rate() -> f64 {
    0.001
}
fn default_transformer_d_model() -> usize {
    32
}
fn default_transformer_heads() -> usize {
    4
}
fn default_transformer_layers() -> usize {
    1
}
fn default_transformer_context() -> usize {
    64
}
fn default_transformer_ff_size() -> usize {
    128
}

fn default_language_epochs() -> usize {
    30
}
fn default_language_learning_rate() -> f64 {
    0.05
}
fn default_language_hidden_size() -> usize {
    32
}
fn default_language_max_vocab() -> usize {
    4000
}
fn default_language_seed() -> u64 {
    42
}

#[derive(Debug, Deserialize)]
struct LanguageGenerateRequest {
    #[serde(default)]
    model_id: Option<String>,
    prompt: String,
    #[serde(default = "default_language_generation_length")]
    max_new_tokens: usize,
    #[serde(default = "default_language_temperature")]
    temperature: f64,
    #[serde(default = "default_language_seed")]
    seed: u64,
}

fn default_language_generation_length() -> usize {
    24
}
fn default_language_temperature() -> f64 {
    0.8
}

fn language_model_dir(state: &AppState) -> PathBuf {
    state.root.join("models").join("language")
}

fn transformer_model_dir(state: &AppState) -> PathBuf {
    language_model_dir(state).join("transformer")
}

fn read_latest_language_model_id(state: &AppState) -> Option<String> {
    read_json_opt(&language_model_dir(state).join("latest.json"))?
        .get("model_id")?
        .as_str()
        .map(str::to_string)
}

fn read_latest_transformer_model_id(state: &AppState) -> Option<String> {
    read_json_opt(&transformer_model_dir(state).join("latest.json"))?
        .get("model_id")?
        .as_str()
        .map(str::to_string)
}

fn valid_language_model_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 80 && id.chars().all(|ch| ch.is_ascii_alphanumeric() || ch == '-')
}

async fn api_language_status(State(state): State<AppState>) -> Json<Value> {
    let latest_id = read_latest_language_model_id(&state);
    let latest = latest_id.as_ref().and_then(|id| {
        let checkpoint = language_model_dir(&state).join(format!("{id}.json"));
        let report = state
            .root
            .join("reports")
            .join("language")
            .join(format!("{id}.json"));
        let metrics = read_json_opt(&report);
        Some(json!({
            "model_id": id,
            "checkpoint": checkpoint.display().to_string(),
            "available": checkpoint.is_file(),
            "report": metrics,
        }))
    });
    let latest_transformer_id = read_latest_transformer_model_id(&state);
    let latest_transformer = latest_transformer_id.as_ref().map(|id| {
        let checkpoint = transformer_model_dir(&state).join(format!("{id}.json"));
        let report = state
            .root
            .join("reports")
            .join("language")
            .join("transformer")
            .join(format!("{id}.json"));
        json!({
            "model_id": id,
            "checkpoint": checkpoint.display().to_string(),
            "available": checkpoint.is_file(),
            "report": read_json_opt(&report),
        })
    });
    Json(json!({
        "model_type": "neural_bigram_language_model",
        "architecture": "token_embedding_plus_linear_softmax",
        "context_tokens": 1,
        "validation_split": "document_level",
        "transformer": false,
        "trained_from_scratch": true,
        "latest": latest,
        "transformer_architecture": "stacked_decoder_only_causal_multi_head_attention",
        "transformer_trained_from_scratch": true,
        "transformer_training": TRANSFORMER_TRAINING_IN_PROGRESS.load(Ordering::Acquire) != 0,
        "latest_transformer": latest_transformer,
        "message": if latest_transformer.is_some() { "A Hana Transformer checkpoint trained from random initialization is available." } else if latest.is_some() { "A Hana neural bigram checkpoint is available; the Transformer has not been trained yet." } else { "No Hana language model has been trained yet. Provide a UTF-8 text corpus and train the first model." }
    }))
}

async fn api_language_train(
    State(state): State<AppState>,
    Json(payload): Json<LanguageTrainRequest>,
) -> Result<Json<Value>, ApiError> {
    if payload.documents.len() > 10_000 {
        return Err(ApiError::bad_request(
            "documents must contain at most 10000 text entries",
        ));
    }
    if payload
        .documents
        .iter()
        .filter(|text| !text.trim().is_empty())
        .count()
        < 2
    {
        return Err(ApiError::bad_request(
            "At least two non-empty documents are required for document-level validation",
        ));
    }
    if payload.documents.iter().any(|text| text.len() > 256 * 1024) {
        return Err(ApiError::bad_request(
            "Each text document must be at most 256 KiB",
        ));
    }
    let config = LanguageTrainConfig {
        epochs: payload.epochs,
        learning_rate: payload.learning_rate,
        hidden_size: payload.hidden_size,
        max_vocab: payload.max_vocab,
        seed: payload.seed,
    };
    if config.epochs == 0
        || config.epochs > 500
        || config.hidden_size == 0
        || config.hidden_size > 512
        || config.max_vocab < 8
        || config.max_vocab > 50_000
    {
        return Err(ApiError::bad_request(
            "epochs must be 1..500, hidden_size 1..512, max_vocab 8..50000",
        ));
    }
    if payload
        .max_vocab
        .checked_mul(payload.hidden_size)
        .is_none_or(|size| size > 1_000_000)
    {
        return Err(ApiError::bad_request(
            "max_vocab * hidden_size must not exceed 1,000,000 parameters per projection",
        ));
    }
    if !config.learning_rate.is_finite() || !(0.000001..=1.0).contains(&config.learning_rate) {
        return Err(ApiError::bad_request(
            "learning_rate must be between 0.000001 and 1.0",
        ));
    }
    let _training_guard = LanguageTrainingGuard::acquire()?;
    let root = state.root.clone();
    let model_id = format!(
        "hana-lm-{}-{}",
        unix_timestamp(),
        NEXT_LANGUAGE_MODEL_ID.fetch_add(1, Ordering::Relaxed)
    );
    let documents = payload.documents;
    let result = tokio::task::spawn_blocking(move || -> anyhow::Result<Value> {
        let (model, report) = train_language_model(&documents, &config)?;
        let checkpoint_path = root.join("models").join("language").join(format!("{model_id}.json"));
        let report_path = root.join("reports").join("language").join(format!("{model_id}.json"));
        let bundle = LanguageCheckpoint { model, config, report: report.clone() };
        bundle.save(&checkpoint_path)?;
        if let Some(parent) = report_path.parent() { fs::create_dir_all(parent)?; }
        fs::write(&report_path, serde_json::to_vec_pretty(&report)?)?;
        let latest_path = root.join("models").join("language").join("latest.json");
        fs::write(&latest_path, serde_json::to_vec_pretty(&json!({ "model_id": model_id, "checkpoint": checkpoint_path.display().to_string() }))?)?;
        Ok(json!({
            "model_id": model_id,
            "checkpoint": checkpoint_path.display().to_string(),
            "report_path": report_path.display().to_string(),
            "report": report,
            "trained_from_scratch": true,
        }))
    }).await.map_err(ApiError::internal)?.map_err(ApiError::internal)?;
    Ok(Json(result))
}

async fn api_language_generate(
    State(state): State<AppState>,
    Json(payload): Json<LanguageGenerateRequest>,
) -> Result<Json<Value>, ApiError> {
    let prompt = payload.prompt.trim().to_string();
    if prompt.is_empty() || prompt.chars().count() > 4000 {
        return Err(ApiError::bad_request(
            "prompt must contain 1 to 4000 characters",
        ));
    }
    if payload.max_new_tokens == 0 || payload.max_new_tokens > 128 {
        return Err(ApiError::bad_request(
            "max_new_tokens must be between 1 and 128",
        ));
    }
    if !payload.temperature.is_finite() || !(0.1..=2.0).contains(&payload.temperature) {
        return Err(ApiError::bad_request(
            "temperature must be between 0.1 and 2.0",
        ));
    }
    let model_id = payload
        .model_id
        .or_else(|| read_latest_language_model_id(&state))
        .ok_or_else(|| {
            ApiError::new(
                StatusCode::NOT_FOUND,
                "No trained Hana language model is available",
            )
        })?;
    if !valid_language_model_id(&model_id) {
        return Err(ApiError::bad_request("Invalid model_id"));
    }
    let checkpoint_path = language_model_dir(&state).join(format!("{model_id}.json"));
    let max_new_tokens = payload.max_new_tokens;
    let temperature = payload.temperature;
    let seed = payload.seed;
    let result = tokio::task::spawn_blocking(move || -> anyhow::Result<String> {
        let bundle = LanguageCheckpoint::load(&checkpoint_path)?;
        bundle
            .model
            .generate(&prompt, max_new_tokens, temperature, seed)
    })
    .await
    .map_err(ApiError::internal)?
    .map_err(ApiError::internal)?;
    Ok(Json(
        json!({ "model_id": model_id, "model_type": "neural_bigram_language_model", "generated_text": result, "trained_from_scratch": true }),
    ))
}

async fn api_language_transformer_train(
    State(state): State<AppState>,
    Json(payload): Json<TransformerTrainRequest>,
) -> Result<Json<Value>, ApiError> {
    if payload.documents.len() > 10_000 {
        return Err(ApiError::bad_request(
            "documents must contain at most 10000 text entries",
        ));
    }
    if payload
        .documents
        .iter()
        .filter(|text| !text.trim().is_empty())
        .count()
        < 2
    {
        return Err(ApiError::bad_request(
            "At least two non-empty documents are required for Transformer validation",
        ));
    }
    if payload.documents.iter().any(|text| text.len() > 256 * 1024) {
        return Err(ApiError::bad_request(
            "Each text document must be at most 256 KiB",
        ));
    }
    if !(1..=100).contains(&payload.epochs)
        || !(4..=128).contains(&payload.d_model)
        || !(1..=16).contains(&payload.n_heads)
        || !(1..=8).contains(&payload.n_layers)
        || payload.d_model % payload.n_heads != 0
        || !(2..=256).contains(&payload.max_seq_len)
        || !(1..=512).contains(&payload.ff_hidden_size)
        || !(137..=50_000).contains(&payload.max_vocab)
    {
        return Err(ApiError::bad_request(
            "Transformer limits: epochs 1..100, d_model 4..128, n_heads 1..16 (must divide d_model), n_layers 1..8, max_seq_len 2..256, ff_hidden_size 1..512, max_vocab 137..50000 (Vietnamese/ASCII fallback alphabet)",
        ));
    }
    if payload
        .max_vocab
        .checked_mul(payload.d_model)
        .is_none_or(|size| size > 1_000_000)
    {
        return Err(ApiError::bad_request(
            "max_vocab * d_model must not exceed 1,000,000 embedding parameters",
        ));
    }
    if !payload.learning_rate.is_finite() || !(0.00001..=0.1).contains(&payload.learning_rate) {
        return Err(ApiError::bad_request(
            "Transformer learning_rate must be between 0.00001 and 0.1",
        ));
    }

    let _training_guard = TransformerTrainingGuard::acquire()?;
    let root = state.root.clone();
    let model_id = format!(
        "hana-transformer-{}-{}",
        unix_timestamp(),
        NEXT_LANGUAGE_MODEL_ID.fetch_add(1, Ordering::Relaxed)
    );
    let config = TransformerTrainConfig {
        epochs: payload.epochs,
        learning_rate: payload.learning_rate,
        d_model: payload.d_model,
        n_heads: payload.n_heads,
        n_layers: payload.n_layers,
        max_seq_len: payload.max_seq_len,
        ff_hidden_size: payload.ff_hidden_size,
        max_vocab: payload.max_vocab,
        seed: payload.seed,
    };
    let documents = payload.documents;
    let result = tokio::task::spawn_blocking(move || -> anyhow::Result<Value> {
        let (model, report) = train_transformer_language_model(&documents, &config)?;
        let checkpoint_path = root
            .join("models")
            .join("language")
            .join("transformer")
            .join(format!("{model_id}.json"));
        let report_path = root
            .join("reports")
            .join("language")
            .join("transformer")
            .join(format!("{model_id}.json"));
        let bundle = TransformerCheckpoint {
            model,
            config,
            report: report.clone(),
        };
        bundle.save(&checkpoint_path)?;
        if let Some(parent) = report_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&report_path, serde_json::to_vec_pretty(&report)?)?;
        let latest_path = root
            .join("models")
            .join("language")
            .join("transformer")
            .join("latest.json");
        fs::write(
            &latest_path,
            serde_json::to_vec_pretty(&json!({
                "model_id": model_id,
                "checkpoint": checkpoint_path.display().to_string()
            }))?,
        )?;
        Ok(json!({
            "model_id": model_id,
            "checkpoint": checkpoint_path.display().to_string(),
            "report_path": report_path.display().to_string(),
            "report": report,
            "trained_from_scratch": true,
        }))
    })
    .await
    .map_err(ApiError::internal)?
    .map_err(ApiError::internal)?;
    Ok(Json(result))
}

async fn api_language_transformer_generate(
    State(state): State<AppState>,
    Json(payload): Json<LanguageGenerateRequest>,
) -> Result<Json<Value>, ApiError> {
    let prompt = payload.prompt.trim().to_string();
    if prompt.is_empty() || prompt.chars().count() > 4000 {
        return Err(ApiError::bad_request(
            "prompt must contain 1 to 4000 characters",
        ));
    }
    if payload.max_new_tokens == 0 || payload.max_new_tokens > 128 {
        return Err(ApiError::bad_request(
            "max_new_tokens must be between 1 and 128",
        ));
    }
    if !payload.temperature.is_finite() || !(0.1..=2.0).contains(&payload.temperature) {
        return Err(ApiError::bad_request(
            "temperature must be between 0.1 and 2.0",
        ));
    }
    let model_id = payload
        .model_id
        .or_else(|| read_latest_transformer_model_id(&state))
        .ok_or_else(|| {
            ApiError::new(
                StatusCode::NOT_FOUND,
                "No trained Hana Transformer checkpoint is available",
            )
        })?;
    if !valid_language_model_id(&model_id) {
        return Err(ApiError::bad_request("Invalid model_id"));
    }
    let checkpoint_path = transformer_model_dir(&state).join(format!("{model_id}.json"));
    let max_new_tokens = payload.max_new_tokens;
    let temperature = payload.temperature;
    let seed = payload.seed;
    let result = tokio::task::spawn_blocking(move || -> anyhow::Result<(String, usize)> {
        let bundle = TransformerCheckpoint::load(&checkpoint_path)?;
        let generated = bundle
            .model
            .generate(&prompt, max_new_tokens, temperature, seed)?;
        Ok((generated, bundle.model.config.n_layers))
    })
    .await
    .map_err(ApiError::internal)?
    .map_err(ApiError::internal)?;
    Ok(Json(json!({
        "model_id": model_id,
        "model_type": "hana_transformer_decoder",
        "generated_text": result.0,
        "n_layers": result.1,
        "trained_from_scratch": true,
    })))
}

async fn api_evaluation(State(state): State<AppState>) -> Json<Value> {
    Json(json!({
        "test": read_json_opt(&report_path(&state, "test_metrics.json")),
        "compare": read_json_opt(&report_path(&state, "compare.json")),
        "cv": read_json_opt(&report_path(&state, "cv.json")),
        "tuning": read_json_opt(&report_path(&state, "tuning.json")),
    }))
}

fn list_report_files(state: &AppState) -> Vec<Value> {
    let dir = state.root.join("reports").join("metrics");
    let mut entries: Vec<Value> = Vec::new();
    let Ok(read_dir) = fs::read_dir(&dir) else {
        return entries;
    };
    for entry in read_dir.flatten() {
        let path = entry.path();
        if path.extension().and_then(|ext| ext.to_str()) != Some("json") {
            continue;
        }
        let Some(name) = path.file_stem().and_then(|stem| stem.to_str()) else {
            continue;
        };
        let metadata = entry.metadata().ok();
        let size_bytes = metadata.as_ref().map(|m| m.len()).unwrap_or(0);
        let modified_at = metadata
            .and_then(|m| m.modified().ok())
            .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
            .map(|duration| duration.as_secs());
        let value = read_json_opt(&path);
        let summary = value.as_ref().map(|v| {
            let training = v.get("training").unwrap_or(v);
            let evaluation = v.get("evaluation").filter(|item| !item.is_null());
            json!({
                "type": v.get("model_type").or_else(|| training.get("model_type")).and_then(|x| x.as_str()).unwrap_or("report"),
                "accuracy": evaluation.and_then(|e| e.get("accuracy")).or_else(|| v.get("accuracy")).or_else(|| v.get("accuracy_mean")).cloned(),
                "val_accuracy": training.get("val_accuracy").cloned(),
                "val_loss": training.get("val_loss").cloned(),
                "test_loss": evaluation.and_then(|e| e.get("loss")).cloned(),
                "macro_f1": evaluation.and_then(|e| e.get("per_class")).and_then(|classes| classes.as_object()).map(|classes| {
                    let scores: Vec<f64> = classes.values().filter_map(|m| m.get("f1").and_then(Value::as_f64)).collect();
                    if scores.is_empty() { 0.0 } else { scores.iter().sum::<f64>() / scores.len() as f64 }
                }),
                "dataset_id": v.get("dataset_id").cloned(),
                "status": v.get("status").cloned(),
                "n_samples": evaluation.and_then(|e| e.get("n_samples")).or_else(|| v.get("n_samples")).cloned(),
                "n_trials": v.get("n_trials").cloned(),
                "entries": v.get("results").or_else(|| v.get("trials")).or_else(|| v.get("folds")).and_then(|x| x.as_array()).map(|a| a.len()),
            })
        });
        entries.push(json!({
            "name": name,
            "file": format!("{name}.json"),
            "size_bytes": size_bytes,
            "modified_at": modified_at,
            "summary": summary,
        }));
    }
    entries.sort_by(|a, b| {
        b["modified_at"]
            .as_u64()
            .unwrap_or(0)
            .cmp(&a["modified_at"].as_u64().unwrap_or(0))
            .then_with(|| a["name"].as_str().cmp(&b["name"].as_str()))
    });
    entries
}

async fn api_experiments(State(state): State<AppState>) -> Json<Value> {
    Json(json!({
        "dir": state.root.join("reports").join("metrics").display().to_string(),
        "reports": list_report_files(&state),
    }))
}

fn valid_report_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '-')
}

async fn api_experiment(
    State(state): State<AppState>,
    AxumPath(name): AxumPath<String>,
) -> Result<Json<Value>, ApiError> {
    if !valid_report_name(&name) {
        return Err(ApiError::bad_request("Invalid experiment name"));
    }
    let path = report_path(&state, &format!("{name}.json"));
    let value = read_json_opt(&path).ok_or_else(|| {
        ApiError::new(StatusCode::NOT_FOUND, format!("Report '{name}' not found"))
    })?;
    Ok(Json(json!({
        "name": name,
        "file": path.display().to_string(),
        "data": value,
    })))
}

async fn api_config(State(state): State<AppState>) -> Json<Value> {
    let path = state.root.join("configs").join("train.json");
    Json(json!({
        "path": path.display().to_string(),
        "config": read_json_opt(&path),
        "tune_grid": read_text_opt(&state.root.join("configs").join("tune.json"))
            .and_then(|text| serde_json::from_str::<Value>(&text).ok()),
    }))
}

// ---------------------------------------------------------------------------
// Embedded dashboard assets
// ---------------------------------------------------------------------------

async fn index() -> Html<&'static str> {
    Html(INDEX_HTML)
}

fn static_asset(content_type: &'static str, body: &'static str) -> Response {
    let mut response = body.into_response();
    response
        .headers_mut()
        .insert(header::CONTENT_TYPE, content_type.parse().unwrap());
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, "no-cache".parse().unwrap());
    response
}

async fn app_js() -> Response {
    static_asset("application/javascript; charset=utf-8", APP_JS)
}

async fn style_css() -> Response {
    static_asset("text/css; charset=utf-8", STYLE_CSS)
}

/// Dot-segment guard used by tests and static helpers.
#[allow(dead_code)]
fn is_safe_relative(path: &Path) -> bool {
    path.components().all(|component| {
        matches!(
            component,
            std::path::Component::Normal(_)
                | std::path::Component::CurDir
                | std::path::Component::ParentDir
        )
    })
}

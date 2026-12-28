//! Local MobileCLIP-S0 embedding adapter and semantic image clustering.
//!
//! The official MobileCLIP-S0 checkpoint is a PyTorch model. Hana keeps its
//! core in Rust and talks only to a loopback sidecar for the model forward pass;
//! no image is sent to a remote inference provider.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use axum::extract::State;
use axum::http::StatusCode;
use axum::Json;
use futures_util::stream::{FuturesUnordered, StreamExt};
use reqwest::Url;
use serde::Deserialize;
use serde_json::{json, Value};

use super::{ApiError, AppState};

const INBOX_REL: &str = "data/raw/images/uploads";
const REPORT_REL: &str = "reports/images/mobileclip-semantic-clusters.json";
const MAX_IMAGES: usize = 500;
const MAX_IMAGE_BYTES: usize = 16 * 1024 * 1024;
const EMBEDDING_DIM: usize = 512;

fn base_url() -> Result<Url, ApiError> {
    let raw = std::env::var("HANA_MOBILECLIP_URL")
        .unwrap_or_else(|_| "http://127.0.0.1:8099".to_string());
    let url = Url::parse(&raw)
        .map_err(|error| ApiError::bad_request(format!("Invalid HANA_MOBILECLIP_URL: {error}")))?;
    let host = url.host_str().unwrap_or_default();
    if !matches!(host, "localhost" | "127.0.0.1" | "::1" | "[::1]")
        || !matches!(url.scheme(), "http" | "https")
        || !url.username().is_empty()
        || url.password().is_some()
    {
        return Err(ApiError::bad_request(
            "MobileCLIP adapter is local-only; use localhost, 127.0.0.1 or ::1",
        ));
    }
    Ok(url)
}

fn client() -> Result<reqwest::Client, ApiError> {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(3))
        .timeout(Duration::from_secs(45))
        .build()
        .map_err(ApiError::internal)
}

fn endpoint(base: &Url, path: &str) -> Result<Url, ApiError> {
    base.join(path).map_err(ApiError::internal)
}

pub async fn status(State(state): State<AppState>) -> Json<Value> {
    let latest_report = fs::read(state.root.join(REPORT_REL))
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok());
    let base = match base_url() {
        Ok(url) => url,
        Err(error) => {
            return Json(
                json!({"configured": false, "online": false, "privacy": "local_only", "error": error.to_string(), "latest_report": latest_report}),
            );
        }
    };
    let result = async {
        let response = client()?
            .get(endpoint(&base, "health")?)
            .send()
            .await
            .map_err(|error| {
                ApiError::new(
                    StatusCode::SERVICE_UNAVAILABLE,
                    format!("Local MobileCLIP sidecar is not reachable: {error}"),
                )
            })?;
        if !response.status().is_success() {
            return Err(ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                format!("MobileCLIP sidecar returned HTTP {}", response.status()),
            ));
        }
        response.json::<Value>().await.map_err(ApiError::internal)
    }
    .await;
    match result {
        Ok(health) => Json(json!({
            "configured": true,
            "online": health["model"] == "MobileCLIP-S0" && health["ready"] == true,
            "model": health["model"],
            "embedding_dim": health["embedding_dim"],
            "device": health["device"],
            "privacy": "local_only",
            "health": health,
            "latest_report": latest_report,
        })),
        Err(error) => Json(json!({
            "configured": true,
            "online": false,
            "base_url": base.as_str(),
            "privacy": "local_only",
            "error": error.to_string(),
            "latest_report": latest_report,
        })),
    }
}

#[derive(Debug, Deserialize)]
pub struct SemanticClusterRequest {
    pub clusters: Option<usize>,
}

#[derive(Debug)]
struct EmbeddedImage {
    path: String,
    vector: Vec<f32>,
}

fn collect_images(dir: &Path, output: &mut Vec<PathBuf>) -> Result<(), ApiError> {
    if !dir.exists() {
        return Ok(());
    }
    for entry in fs::read_dir(dir).map_err(ApiError::internal)? {
        let entry = entry.map_err(ApiError::internal)?;
        let path = entry.path();
        let kind = entry.file_type().map_err(ApiError::internal)?;
        if kind.is_symlink() {
            continue;
        }
        if kind.is_dir() {
            collect_images(&path, output)?;
        } else if kind.is_file()
            && matches!(
                path.extension()
                    .and_then(|ext| ext.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase()
                    .as_str(),
                "png" | "jpg" | "jpeg" | "bmp"
            )
        {
            output.push(path);
        }
    }
    Ok(())
}

fn normalize_embedding(mut vector: Vec<f32>) -> Result<Vec<f32>, String> {
    if vector.len() != EMBEDDING_DIM {
        return Err(format!(
            "MobileCLIP-S0 embedding must contain {EMBEDDING_DIM} values; got {}",
            vector.len()
        ));
    }
    if vector.iter().any(|value| !value.is_finite()) {
        return Err("embedding contains NaN or infinity".into());
    }
    let norm = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
    if !norm.is_finite() || norm <= f32::EPSILON {
        return Err("embedding has zero or invalid norm".into());
    }
    for value in &mut vector {
        *value /= norm;
    }
    Ok(vector)
}

async fn embed_one(
    client: reqwest::Client,
    base: Url,
    root: PathBuf,
    path: PathBuf,
) -> Result<EmbeddedImage, (String, String)> {
    let relative = path
        .strip_prefix(&root)
        .map(|value| value.to_string_lossy().replace('\\', "/"))
        .unwrap_or_else(|_| "unknown".into());
    let result = async {
        let bytes = tokio::fs::read(&path)
            .await
            .map_err(|error| format!("cannot read image: {error}"))?;
        if bytes.is_empty() || bytes.len() > MAX_IMAGE_BYTES {
            return Err(format!(
                "image must be between 1 byte and {MAX_IMAGE_BYTES} bytes"
            ));
        }
        let mime = match path
            .extension()
            .and_then(|ext| ext.to_str())
            .unwrap_or("")
            .to_ascii_lowercase()
            .as_str()
        {
            "png" => "image/png",
            "jpg" | "jpeg" => "image/jpeg",
            "bmp" => "image/bmp",
            _ => return Err("unsupported image extension".into()),
        };
        let response = client
            .post(endpoint(&base, "embed").map_err(|error| error.to_string())?)
            .header(reqwest::header::CONTENT_TYPE, mime)
            .body(bytes)
            .send()
            .await
            .map_err(|error| format!("local MobileCLIP inference failed: {error}"))?;
        if !response.status().is_success() {
            return Err(format!(
                "MobileCLIP sidecar returned HTTP {}",
                response.status()
            ));
        }
        let value: Value = response
            .json()
            .await
            .map_err(|error| format!("invalid MobileCLIP response: {error}"))?;
        if value["model"] != "MobileCLIP-S0" {
            return Err("sidecar did not identify itself as MobileCLIP-S0".into());
        }
        let vector = serde_json::from_value::<Vec<f32>>(value["embedding"].clone())
            .map_err(|error| format!("missing/invalid embedding: {error}"))?;
        let vector = normalize_embedding(vector)?;
        Ok(EmbeddedImage {
            path: relative.clone(),
            vector,
        })
    }
    .await;
    result.map_err(|error| (relative, error))
}

fn cosine_distance(left: &[f32], right: &[f32]) -> f32 {
    1.0 - left
        .iter()
        .zip(right)
        .map(|(a, b)| a * b)
        .sum::<f32>()
        .clamp(-1.0, 1.0)
}

fn cluster_embeddings(images: &[EmbeddedImage], requested: usize) -> Value {
    let mut centers = vec![images[0].vector.clone()];
    while centers.len() < requested {
        let next = images
            .iter()
            .max_by(|left, right| {
                let left_distance = centers
                    .iter()
                    .map(|center| cosine_distance(&left.vector, center))
                    .fold(f32::INFINITY, f32::min);
                let right_distance = centers
                    .iter()
                    .map(|center| cosine_distance(&right.vector, center))
                    .fold(f32::INFINITY, f32::min);
                left_distance.total_cmp(&right_distance)
            })
            .expect("images is non-empty");
        centers.push(next.vector.clone());
    }
    let mut labels = vec![usize::MAX; images.len()];
    let mut iterations = 0usize;
    for iteration in 0..40 {
        let mut changed = false;
        for (index, image) in images.iter().enumerate() {
            let best = centers
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    cosine_distance(&image.vector, a).total_cmp(&cosine_distance(&image.vector, b))
                })
                .map(|(i, _)| i)
                .unwrap_or(0);
            changed |= labels[index] != best;
            labels[index] = best;
        }
        let mut sums = vec![vec![0.0f32; EMBEDDING_DIM]; requested];
        let mut counts = vec![0usize; requested];
        for (image, label) in images.iter().zip(&labels) {
            counts[*label] += 1;
            for (sum, value) in sums[*label].iter_mut().zip(&image.vector) {
                *sum += value;
            }
        }
        for index in 0..requested {
            if counts[index] > 0 {
                let norm = sums[index]
                    .iter()
                    .map(|value| value * value)
                    .sum::<f32>()
                    .sqrt()
                    .max(f32::EPSILON);
                for value in &mut sums[index] {
                    *value /= norm;
                }
                centers[index] = sums[index].clone();
            }
        }
        iterations = iteration + 1;
        if !changed {
            break;
        }
    }
    let groups = (0..requested).map(|cluster_id| {
        let members = images.iter().zip(&labels).filter(|(_, label)| **label == cluster_id).map(|(image, _)| image.path.clone()).collect::<Vec<_>>();
        let representative = images.iter().zip(&labels).filter(|(_, label)| **label == cluster_id)
            .min_by(|(a, _), (b, _)| cosine_distance(&a.vector, &centers[cluster_id]).total_cmp(&cosine_distance(&b.vector, &centers[cluster_id])))
            .map(|(image, _)| image.path.clone()).unwrap_or_default();
        json!({"cluster_id": cluster_id, "image_count": members.len(), "representative": representative, "members": members})
    }).collect::<Vec<_>>();
    let assignments = images.iter().zip(&labels).map(|(image, label)| json!({"path": image.path, "cluster_id": label, "cosine_distance": cosine_distance(&image.vector, &centers[*label])})).collect::<Vec<_>>();
    json!({"algorithm": "MobileCLIP-S0 normalized image embeddings + cosine k-means", "model": "MobileCLIP-S0", "embedding_dim": EMBEDDING_DIM, "requested_clusters": requested, "iterations": iterations, "image_count": images.len(), "clusters": groups, "assignments": assignments, "limitation": "Semantic similarity is an embedding-space estimate, not a verified object label. Review cluster membership before using any label for training."})
}

/// POST /api/images/mobileclip/cluster — semantic grouping using local MobileCLIP-S0.
pub async fn cluster(
    State(state): State<AppState>,
    Json(payload): Json<SemanticClusterRequest>,
) -> Result<Json<Value>, ApiError> {
    let _guard = super::image_lab::ImageJobGuard::acquire(&state)?;
    let requested = payload.clusters.unwrap_or(4);
    if !(2..=64).contains(&requested) {
        return Err(ApiError::bad_request("clusters must be between 2 and 64"));
    }
    let base = base_url()?;
    let client = client()?;
    let mut paths = Vec::new();
    collect_images(&state.root.join(INBOX_REL), &mut paths)?;
    paths.sort();
    if paths.is_empty() {
        return Err(ApiError::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "Image inbox is empty; upload images before semantic clustering",
        ));
    }
    if paths.len() > MAX_IMAGES {
        return Err(ApiError::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            format!("MobileCLIP semantic clustering is limited to {MAX_IMAGES} images per batch"),
        ));
    }
    let count = paths.len();
    let root = state.root.clone();
    let mut pending = FuturesUnordered::new();
    let mut iterator = paths.into_iter();
    for _ in 0..4 {
        if let Some(path) = iterator.next() {
            pending.push(embed_one(client.clone(), base.clone(), root.clone(), path));
        }
    }
    let mut embedded = Vec::with_capacity(count);
    let mut errors = Vec::new();
    while let Some(result) = pending.next().await {
        match result {
            Ok(image) => embedded.push(image),
            Err((path, error)) => errors.push(json!({"path": path, "error": error})),
        }
        if let Some(path) = iterator.next() {
            pending.push(embed_one(client.clone(), base.clone(), root.clone(), path));
        }
    }
    embedded.sort_by(|a, b| a.path.cmp(&b.path));
    if embedded.len() < requested {
        return Err(ApiError::new(StatusCode::UNPROCESSABLE_ENTITY, format!("Only {} images received valid MobileCLIP embeddings; at least {requested} are needed", embedded.len())));
    }
    let mut report = cluster_embeddings(&embedded, requested);
    report["source_image_count"] = json!(count);
    report["failed_count"] = json!(errors.len());
    report["errors"] = json!(errors);
    report["label_status"] = json!("unreviewed");
    report["created_at"] = json!(hana::data::versioning::unix_timestamp());
    let report_path = state.root.join(REPORT_REL);
    if let Some(parent) = report_path.parent() {
        fs::create_dir_all(parent).map_err(ApiError::internal)?;
    }
    fs::write(
        &report_path,
        serde_json::to_vec_pretty(&report).map_err(ApiError::internal)?,
    )
    .map_err(ApiError::internal)?;
    Ok(Json(json!({"report_path": REPORT_REL, "report": report})))
}

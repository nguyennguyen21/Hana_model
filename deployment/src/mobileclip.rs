//! Local MobileCLIP-S0 embedding adapter and semantic image clustering.
//!
//! The official MobileCLIP-S0 checkpoint is a PyTorch model. Hana keeps its
//! core in Rust and talks only to a loopback sidecar for the model forward pass;
//! no image is sent to a remote inference provider.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use futures_util::stream::{FuturesUnordered, StreamExt};
use reqwest::Url;
use serde::Deserialize;
use serde_json::{Value, json};

use super::{ApiError, AppState};

const INBOX_REL: &str = "data/raw/images/uploads";
const REPORT_REL: &str = "reports/images/mobileclip-semantic-clusters.json";
const MEMORY_REL: &str = "reports/images/image-memory.json";
const MAX_IMAGES: usize = 500;
const MAX_IMAGE_BYTES: usize = 16 * 1024 * 1024;
const EMBEDDING_DIM: usize = 512;
const MAX_EVALUATION_REFERENCES: usize = 8;
// A small top-1/top-2 gap is a conservative ambiguity flag, not a probability threshold.
const AMBIGUOUS_MARGIN: f64 = 0.02;
const ROLE_AMBIGUOUS_MARGIN: f32 = 0.012;
const REFERENCE_ROLES: [&str; 5] = ["subject", "style", "composition", "color", "detail"];

fn infer_reference_role(image_vector: &[f32], role_vectors: &[Vec<f32>]) -> (String, f32, f32) {
    let mut ranked = role_vectors
        .iter()
        .enumerate()
        .map(|(index, vector)| (index, 1.0 - cosine_distance(image_vector, vector)))
        .collect::<Vec<_>>();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    let (index, best) = ranked.first().copied().unwrap_or((usize::MAX, 0.0));
    let margin = best - ranked.get(1).map(|item| item.1).unwrap_or(0.0);
    let role = if margin < ROLE_AMBIGUOUS_MARGIN || index >= REFERENCE_ROLES.len() {
        "general"
    } else {
        REFERENCE_ROLES[index]
    };
    (role.to_string(), best, margin)
}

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

#[derive(Debug, Deserialize)]
pub struct MemorySearchRequest {
    pub query_path: String,
    pub limit: Option<usize>,
}

#[derive(Debug, Deserialize)]
pub struct ImageTextMatchRequest {
    pub query_path: String,
    pub candidates: Vec<String>,
    pub limit: Option<usize>,
}

#[derive(Debug, Deserialize)]
pub struct ImageTextBatchRequest {
    pub candidates: Vec<String>,
}

async fn embed_texts(
    client: &reqwest::Client,
    base: &Url,
    texts: &[String],
) -> Result<Vec<Vec<f32>>, ApiError> {
    let response = client
        .post(endpoint(base, "text-embed")?)
        .json(&json!({"texts":texts}))
        .send()
        .await
        .map_err(|error| {
            ApiError::new(
                StatusCode::BAD_GATEWAY,
                format!("MobileCLIP text inference failed: {error}"),
            )
        })?;
    if !response.status().is_success() {
        return Err(ApiError::new(
            StatusCode::BAD_GATEWAY,
            format!(
                "MobileCLIP text sidecar returned HTTP {}",
                response.status()
            ),
        ));
    }
    let value: Value = response.json().await.map_err(ApiError::internal)?;
    if value["model"] != "MobileCLIP-S0" {
        return Err(ApiError::new(
            StatusCode::BAD_GATEWAY,
            "Text sidecar did not identify itself as MobileCLIP-S0",
        ));
    }
    let vectors = serde_json::from_value::<Vec<Vec<f32>>>(value["embeddings"].clone())
        .map_err(ApiError::internal)?;
    if vectors.len() != texts.len() {
        return Err(ApiError::new(
            StatusCode::BAD_GATEWAY,
            "MobileCLIP returned an unexpected number of text embeddings",
        ));
    }
    vectors
        .into_iter()
        .map(normalize_embedding)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| ApiError::new(StatusCode::BAD_GATEWAY, error))
}

pub async fn image_text_match(
    State(state): State<AppState>,
    Json(payload): Json<ImageTextMatchRequest>,
) -> Result<Json<Value>, ApiError> {
    if payload.candidates.is_empty() || payload.candidates.len() > 64 {
        return Err(ApiError::bad_request(
            "candidates must contain between 1 and 64 descriptions",
        ));
    }
    if payload
        .candidates
        .iter()
        .any(|text| text.trim().is_empty() || text.chars().count() > 500)
    {
        return Err(ApiError::bad_request(
            "each candidate must contain 1 to 500 characters",
        ));
    }
    let query = payload.query_path.replace('\\', "/");
    if !query.starts_with("data/raw/images/uploads/") || query.contains("..") {
        return Err(ApiError::bad_request(
            "query_path must point to an image in Hana's image inbox",
        ));
    }
    let path = state.root.join(&query);
    if !path.is_file() {
        return Err(ApiError::new(
            StatusCode::NOT_FOUND,
            "Query image was not found",
        ));
    }
    let base = base_url()?;
    let http = client()?;
    let image = embed_one(http.clone(), base.clone(), state.root.clone(), path)
        .await
        .map_err(|(_, error)| ApiError::new(StatusCode::BAD_GATEWAY, error))?;
    let text_vectors = embed_texts(&http, &base, &payload.candidates).await?;
    let mut ranked = payload
        .candidates
        .iter()
        .zip(text_vectors)
        .map(|(candidate, vector)| {
            let similarity = 1.0 - cosine_distance(&image.vector, &vector);
            json!({"candidate":candidate,"similarity":similarity})
        })
        .collect::<Vec<_>>();
    ranked.sort_by(|a, b| {
        b["similarity"]
            .as_f64()
            .unwrap_or(0.0)
            .total_cmp(&a["similarity"].as_f64().unwrap_or(0.0))
    });
    ranked.truncate(payload.limit.unwrap_or(ranked.len()).clamp(1, 64));
    let best = ranked
        .first()
        .and_then(|item| item["similarity"].as_f64())
        .unwrap_or(0.0);
    let second = ranked
        .get(1)
        .and_then(|item| item["similarity"].as_f64())
        .unwrap_or(0.0);
    Ok(Json(
        json!({"query_path":image.path,"model":"MobileCLIP-S0","ranked_candidates":ranked,"top_similarity":best,"top_margin":best-second,"status":"ranked_only","interpretation":"relative image-text similarity, not a calibrated probability","note":"Scores rank only the supplied candidates. They are not probabilities and must not be treated as verified labels."}),
    ))
}

/// POST /api/images/mobileclip/classify-batch — rank a whole inbox against one shared label set.
pub async fn classify_batch(
    State(state): State<AppState>,
    Json(payload): Json<ImageTextBatchRequest>,
) -> Result<Json<Value>, ApiError> {
    let _guard = super::image_lab::ImageJobGuard::acquire(&state)?;
    if payload.candidates.is_empty() || payload.candidates.len() > 64 {
        return Err(ApiError::bad_request(
            "candidates must contain between 1 and 64 descriptions",
        ));
    }
    if payload
        .candidates
        .iter()
        .any(|text| text.trim().is_empty() || text.chars().count() > 500)
    {
        return Err(ApiError::bad_request(
            "each candidate must contain 1 to 500 characters",
        ));
    }
    let mut paths = Vec::new();
    collect_images(&state.root.join(INBOX_REL), &mut paths)?;
    paths.sort();
    if paths.is_empty() {
        return Err(ApiError::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "Image inbox is empty; upload images before batch classification",
        ));
    }
    if paths.len() > MAX_IMAGES {
        return Err(ApiError::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            format!("MobileCLIP batch is limited to {MAX_IMAGES} images"),
        ));
    }
    let source_count = paths.len();
    let base = base_url()?;
    let http = client()?;
    // Encode the text labels once; reuse the vectors for every image in this batch.
    let text_vectors = embed_texts(&http, &base, &payload.candidates).await?;
    let root = state.root.clone();
    let mut iterator = paths.into_iter();
    let mut pending = FuturesUnordered::new();
    for _ in 0..4 {
        if let Some(path) = iterator.next() {
            pending.push(embed_one(http.clone(), base.clone(), root.clone(), path));
        }
    }
    let mut results = Vec::with_capacity(source_count);
    let mut errors = Vec::new();
    while let Some(result) = pending.next().await {
        match result {
            Ok(image) => {
                let mut ranked = payload
                    .candidates
                    .iter()
                    .zip(&text_vectors)
                    .map(|(candidate, vector)| {
                        (
                            candidate.clone(),
                            (1.0 - cosine_distance(&image.vector, vector)) as f64,
                        )
                    })
                    .collect::<Vec<_>>();
                ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
                let top = ranked.first().cloned();
                let second = ranked.get(1).map(|item| item.1).unwrap_or(0.0);
                let top_score = top.as_ref().map(|item| item.1).unwrap_or(0.0);
                let margin = top_score - second;
                results.push(json!({
                    "path": image.path,
                    "top_candidate": top.as_ref().map(|item| item.0.clone()),
                    "top_similarity": top_score,
                    "top_margin": margin,
                    "ranked_candidates": ranked.iter().map(|(candidate, similarity)| json!({"candidate":candidate,"similarity":similarity})).collect::<Vec<_>>(),
                    "status": if margin < AMBIGUOUS_MARGIN { "ambiguous" } else { "ranked_only" }
                }));
            }
            Err((path, error)) => errors.push(json!({"path":path,"error":error})),
        }
        if let Some(path) = iterator.next() {
            pending.push(embed_one(http.clone(), base.clone(), root.clone(), path));
        }
    }
    results.sort_by(|a, b| {
        a["path"]
            .as_str()
            .unwrap_or_default()
            .cmp(b["path"].as_str().unwrap_or_default())
    });
    let mut groups = payload
        .candidates
        .iter()
        .map(|candidate| {
            let members = results
                .iter()
                .filter(|item| {
                    item["status"] == "ranked_only" && item["top_candidate"] == *candidate
                })
                .map(|item| item["path"].clone())
                .collect::<Vec<_>>();
            json!({"candidate":candidate,"image_count":members.len(),"images":members})
        })
        .collect::<Vec<_>>();
    groups.sort_by(|a, b| {
        b["image_count"]
            .as_u64()
            .unwrap_or(0)
            .cmp(&a["image_count"].as_u64().unwrap_or(0))
    });
    let ambiguous_images = results
        .iter()
        .filter(|item| item["status"] == "ambiguous")
        .map(|item| json!({"path":item["path"],"top_candidate":item["top_candidate"],"top_margin":item["top_margin"]}))
        .collect::<Vec<_>>();
    let report = json!({
        "schema_version": 1,
        "created_at": hana::data::versioning::unix_timestamp(),
        "model": "MobileCLIP-S0",
        "algorithm": "shared text embeddings + normalized image/text cosine ranking",
        "source_image_count": source_count,
        "classified_count": results.len(),
        "unambiguous_count": results.len() - ambiguous_images.len(),
        "ambiguous_count": ambiguous_images.len(),
        "failed_count": errors.len(),
        "groups": groups,
        "ambiguous_images": ambiguous_images,
        "results": results,
        "errors": errors,
        "status": "ranked_only",
        "ambiguity_rule": format!("top-1/top-2 similarity margin below {AMBIGUOUS_MARGIN:.3} is marked ambiguous; this is a heuristic, not a calibrated confidence threshold"),
        "limitation": "Top candidate is a relative ranking among supplied descriptions, not a calibrated probability or verified label. Ambiguous images are excluded from label groups. Validate thresholds on a labeled dataset before using for training."
    });
    let report_path = state
        .root
        .join("reports/images/mobileclip-image-text-batch.json");
    if let Some(parent) = report_path.parent() {
        fs::create_dir_all(parent).map_err(ApiError::internal)?;
    }
    fs::write(
        &report_path,
        serde_json::to_vec_pretty(&report).map_err(ApiError::internal)?,
    )
    .map_err(ApiError::internal)?;
    Ok(Json(
        json!({"report_path":"reports/images/mobileclip-image-text-batch.json","report":report}),
    ))
}

pub async fn memory(State(state): State<AppState>) -> Json<Value> {
    let path = state.root.join(MEMORY_REL);
    let value = fs::read(path)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
        .unwrap_or_else(|| json!({"model":"MobileCLIP-S0","items":[]}));
    Json(value)
}

pub async fn memory_search(
    State(state): State<AppState>,
    Json(payload): Json<MemorySearchRequest>,
) -> Result<Json<Value>, ApiError> {
    let query = payload.query_path.replace('\\', "/");
    if !query.starts_with("data/raw/images/uploads/") || query.contains("..") {
        return Err(ApiError::bad_request(
            "query_path must point to an image in Hana's image inbox",
        ));
    }
    let path = state.root.join(&query);
    if !path.is_file() {
        return Err(ApiError::new(
            StatusCode::NOT_FOUND,
            "Query image was not found",
        ));
    }
    let base = base_url()?;
    let embedded = embed_one(client()?, base, state.root.clone(), path)
        .await
        .map_err(|(_, error)| ApiError::new(StatusCode::BAD_GATEWAY, error))?;
    let index_path = state.root.join(MEMORY_REL);
    let index = fs::read(index_path)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
        .unwrap_or_else(|| json!({"items":[]}));
    let mut matches = index["items"].as_array().cloned().unwrap_or_default().into_iter().filter_map(|item| {
        let vector = serde_json::from_value::<Vec<f32>>(item["embedding"].clone()).ok()?;
        if vector.len() != EMBEDDING_DIM { return None; }
        let similarity = 1.0 - cosine_distance(&embedded.vector, &vector);
        Some(json!({"path":item["path"],"class":item["class"],"cluster_id":item["cluster_id"],"similarity":similarity}))
    }).collect::<Vec<_>>();
    matches.sort_by(|a, b| {
        b["similarity"]
            .as_f64()
            .unwrap_or(0.0)
            .total_cmp(&a["similarity"].as_f64().unwrap_or(0.0))
    });
    matches.truncate(payload.limit.unwrap_or(12).clamp(1, 50));
    Ok(Json(
        json!({"query_path":embedded.path,"model":"MobileCLIP-S0","matches":matches,"note":"Similarity is cosine similarity in image embedding space, not proof of identical content."}),
    ))
}

/// Retrieve the closest stored image references to a text description.
/// Returned scores are relative cosine similarities, never calibrated confidence.
pub(crate) async fn select_memory_references(
    root: &Path,
    query: &str,
    limit: usize,
) -> Result<Vec<Value>, ApiError> {
    let query = query.trim();
    if query.is_empty() || query.len() > 2_000 {
        return Err(ApiError::bad_request(
            "reference_query must contain 1-2000 characters",
        ));
    }
    let base = base_url()?;
    let http = client()?;
    let vectors = embed_texts(&http, &base, &[query.to_string()]).await?;
    let role_prompts = vec![
        "A reference image focused on the main subject, person, character, animal or object identity".to_string(),
        "A reference image whose strongest information is its artistic style, rendering technique or visual medium".to_string(),
        "A reference image whose strongest information is its composition, camera angle, framing or spatial layout".to_string(),
        "A reference image whose strongest information is its color palette, tone and color grading".to_string(),
        "A reference image focused on texture, surface, fine details and small visual features".to_string(),
    ];
    let role_vectors = embed_texts(&http, &base, &role_prompts).await?;
    let index_path = root.join(MEMORY_REL);
    let index = fs::read(index_path)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
        .unwrap_or_else(|| json!({"items":[]}));
    let canonical_root = root.canonicalize().map_err(ApiError::internal)?;
    let mut candidates = index["items"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .filter_map(|item| {
            let relative = item["path"].as_str()?;
            let normalized = relative.replace('\\', "/");
            if !(normalized.starts_with(INBOX_REL)
                || normalized.starts_with("data/raw/images/shapes/"))
                || normalized.contains("..")
            {
                return None;
            }
            let resolved_path = root.join(&normalized).canonicalize().ok()?;
            if !resolved_path.starts_with(&canonical_root) || !resolved_path.is_file() {
                return None;
            }
            let vector = serde_json::from_value::<Vec<f32>>(item["embedding"].clone()).ok()?;
            if vector.len() != EMBEDDING_DIM || vector.iter().any(|value| !value.is_finite()) {
                return None;
            }
            let similarity = 1.0 - cosine_distance(&vectors[0], &vector);
            let (inferred_role, role_score, role_margin) =
                infer_reference_role(&vector, &role_vectors);
            Some(ReferenceCandidate {
                path: normalized,
                similarity,
                cluster_id: item["cluster_id"].as_i64(),
                vector,
                inferred_role,
                role_similarity: role_score,
                role_margin,
            })
        })
        .collect::<Vec<_>>();
    candidates.sort_by(|a, b| b.similarity.total_cmp(&a.similarity));
    candidates.dedup_by(|a, b| a.path == b.path);
    if candidates.is_empty() {
        return Err(ApiError::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "No usable image embeddings in MobileCLIP memory. Run semantic clustering first.",
        ));
    }
    Ok(select_diverse_references(&candidates, limit.clamp(1, 8)))
}

#[derive(Debug, Clone)]
struct ReferenceCandidate {
    path: String,
    similarity: f32,
    cluster_id: Option<i64>,
    vector: Vec<f32>,
    inferred_role: String,
    role_similarity: f32,
    role_margin: f32,
}

/// Maximal marginal relevance: keep query relevance high while penalizing near-duplicate
/// references. A small same-cluster penalty encourages visual variety without forcing
/// unrelated clusters into the result.
fn select_diverse_references(candidates: &[ReferenceCandidate], limit: usize) -> Vec<Value> {
    const RELEVANCE_WEIGHT: f32 = 0.72;
    const SAME_CLUSTER_PENALTY: f32 = 0.025;
    let mut remaining = (0..candidates.len()).collect::<Vec<_>>();
    let mut selected: Vec<usize> = Vec::new();
    let mut output = Vec::new();
    while !remaining.is_empty() && selected.len() < limit {
        let best_position = remaining
            .iter()
            .enumerate()
            .max_by(|(_, left), (_, right)| {
                let score = |index: usize| {
                    let candidate = &candidates[index];
                    let redundancy = selected
                        .iter()
                        .map(|selected_index| {
                            let other = &candidates[*selected_index];
                            1.0 - cosine_distance(&candidate.vector, &other.vector)
                        })
                        .fold(0.0f32, f32::max)
                        .max(0.0);
                    let same_cluster = candidate.cluster_id.is_some()
                        && selected.iter().any(|selected_index| {
                            candidates[*selected_index].cluster_id == candidate.cluster_id
                        });
                    RELEVANCE_WEIGHT * candidate.similarity
                        - (1.0 - RELEVANCE_WEIGHT) * redundancy
                        - if same_cluster {
                            SAME_CLUSTER_PENALTY
                        } else {
                            0.0
                        }
                };
                score(**left).total_cmp(&score(**right))
            })
            .map(|(position, _)| position)
            .unwrap_or(0);
        let index = remaining.remove(best_position);
        let candidate = &candidates[index];
        let redundancy = selected
            .iter()
            .map(|selected_index| {
                1.0 - cosine_distance(&candidate.vector, &candidates[*selected_index].vector)
            })
            .fold(0.0f32, f32::max)
            .max(0.0);
        let same_cluster = selected.iter().any(|selected_index| {
            candidate.cluster_id.is_some()
                && candidates[*selected_index].cluster_id == candidate.cluster_id
        });
        selected.push(index);
        output.push(json!({
            "path": candidate.path,
            "similarity": candidate.similarity,
            "cluster_id": candidate.cluster_id,
            "selection_rank": selected.len(),
            "redundancy": redundancy,
            "diversity_strategy": "maximal_marginal_relevance",
            "same_cluster_as_previous": same_cluster,
            "inferred_role": candidate.inferred_role,
            "role_similarity": candidate.role_similarity,
            "role_margin": candidate.role_margin,
            "role_inference": "mobileclip_zero_shot_relative_ranking"
        }));
    }
    output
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
            "webp" => "image/webp",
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

/// Compare a generated image with its prompt and the references used for conditioning.
/// Cosine values are relative embedding similarities, not calibrated quality probabilities.
fn bounded_reference_count(requested: usize) -> usize {
    requested.min(MAX_EVALUATION_REFERENCES)
}

fn summarize_reference_roles(reference_scores: &[Value]) -> Value {
    let mut role_scores = serde_json::Map::new();
    for role in [
        "subject",
        "style",
        "composition",
        "color",
        "detail",
        "general",
    ] {
        let scores = reference_scores
            .iter()
            .filter(|item| item["role"].as_str() == Some(role))
            .filter_map(|item| item["similarity"].as_f64())
            .collect::<Vec<_>>();
        if !scores.is_empty() {
            role_scores.insert(
                role.to_string(),
                json!({
                    "count": scores.len(),
                    "mean_cosine_similarity": scores.iter().sum::<f64>() / scores.len() as f64,
                    "max_cosine_similarity": scores.iter().copied().reduce(f64::max)
                }),
            );
        }
    }
    Value::Object(role_scores)
}

pub async fn evaluate_generated_image(
    root: &Path,
    image_relative: &str,
    prompt: &str,
    references: &[Value],
) -> Result<Value, ApiError> {
    if prompt.trim().is_empty() {
        return Err(ApiError::bad_request(
            "A non-empty prompt is required for image evaluation",
        ));
    }
    let normalized_output = image_relative.replace('\\', "/");
    if !normalized_output.starts_with("reports/images/comfyui/outputs/")
        || normalized_output.contains("..")
    {
        return Err(ApiError::bad_request(
            "Generated image must be inside Hana's ComfyUI output folder",
        ));
    }
    // A generation job can contain one manually supplied reference plus the
    // automatically retrieved set. Keep evaluation bounded without discarding
    // the generated image or failing the whole evaluation when that totals 9.
    let requested_reference_count = references.len();
    let evaluated_references = references
        .iter()
        .take(bounded_reference_count(requested_reference_count))
        .collect::<Vec<_>>();
    let omitted_reference_count =
        requested_reference_count.saturating_sub(evaluated_references.len());
    let canonical_root = root.canonicalize().map_err(ApiError::internal)?;
    let output_path = root
        .join(&normalized_output)
        .canonicalize()
        .map_err(ApiError::internal)?;
    if !output_path.starts_with(&canonical_root) || !output_path.is_file() {
        return Err(ApiError::bad_request(
            "Generated image path is outside the workspace",
        ));
    }

    let http = client()?;
    let base = base_url()?;
    let generated = embed_one(http.clone(), base.clone(), root.to_path_buf(), output_path)
        .await
        .map_err(|(_, error)| ApiError::new(StatusCode::BAD_GATEWAY, error))?;
    // The sidecar accepts at most 500 characters per text. Record truncation explicitly.
    let prompt_text = prompt.trim().chars().take(500).collect::<String>();
    let prompt_vectors = embed_texts(&http, &base, &[prompt_text.clone()]).await?;
    let prompt_similarity = 1.0 - cosine_distance(&generated.vector, &prompt_vectors[0]);

    // Break comma/semicolon/newline-separated prompts into independently ranked
    // criteria. This helps expose a weak component hidden by one aggregate score.
    let criteria = split_prompt_criteria(&prompt_text);
    let criterion_vectors = if criteria.is_empty() {
        Vec::new()
    } else {
        embed_texts(&http, &base, &criteria).await?
    };
    let mut criterion_scores = criteria
        .iter()
        .zip(criterion_vectors)
        .map(|(criterion, vector)| {
            json!({
                "criterion": criterion,
                "cosine_similarity": 1.0 - cosine_distance(&generated.vector, &vector)
            })
        })
        .collect::<Vec<_>>();
    criterion_scores.sort_by(|left, right| {
        left["cosine_similarity"]
            .as_f64()
            .unwrap_or(0.0)
            .total_cmp(&right["cosine_similarity"].as_f64().unwrap_or(0.0))
    });
    let criterion_values = criterion_scores
        .iter()
        .filter_map(|item| item["cosine_similarity"].as_f64())
        .collect::<Vec<_>>();
    let criterion_mean = if criterion_values.is_empty() {
        None
    } else {
        Some(criterion_values.iter().sum::<f64>() / criterion_values.len() as f64)
    };
    let criterion_min = criterion_values.iter().copied().reduce(f64::min);

    let mut reference_scores = Vec::new();
    for reference in evaluated_references {
        let raw_path = reference["source_path"].as_str().unwrap_or_default();
        let normalized = raw_path.replace('\\', "/");
        if !(normalized.starts_with(INBOX_REL) || normalized.starts_with("data/raw/images/shapes/"))
            || normalized.contains("..")
        {
            continue;
        }
        let role = reference["role"]
            .as_str()
            .or_else(|| reference["inferred_role"].as_str())
            .filter(|value| {
                matches!(
                    *value,
                    "subject" | "style" | "composition" | "color" | "detail"
                )
            })
            .unwrap_or("general");
        let path = match root.join(&normalized).canonicalize() {
            Ok(path) if path.starts_with(&canonical_root) && path.is_file() => path,
            _ => continue,
        };
        match embed_one(http.clone(), base.clone(), root.to_path_buf(), path).await {
            Ok(reference_image) => reference_scores.push(json!({
                "path": normalized,
                "role": role,
                "similarity": 1.0 - cosine_distance(&generated.vector, &reference_image.vector)
            })),
            Err((path, error)) => {
                reference_scores.push(json!({"path":path,"role":role,"error":error}))
            }
        }
    }
    let valid_scores = reference_scores
        .iter()
        .filter_map(|item| item["similarity"].as_f64())
        .collect::<Vec<_>>();
    let reference_mean = if valid_scores.is_empty() {
        None
    } else {
        Some(valid_scores.iter().sum::<f64>() / valid_scores.len() as f64)
    };
    let reference_max = valid_scores.iter().copied().reduce(f64::max);
    let role_scores = summarize_reference_roles(&reference_scores);
    Ok(json!({
        "model": "MobileCLIP-S0",
        "status": "relative_embedding_measurements",
        "prompt_alignment": {
            "cosine_similarity": prompt_similarity,
            "prompt_characters_used": prompt_text.chars().count(),
            "prompt_truncated": prompt.trim().chars().count() > 500,
            "criteria_count": criterion_scores.len(),
            "criteria_mean_similarity": criterion_mean,
            "lowest_criterion_similarity": criterion_min,
            "criteria_ranked_lowest_first": criterion_scores
        },
        "reference_consistency": {
            "requested_reference_count": requested_reference_count,
            "evaluation_limit": MAX_EVALUATION_REFERENCES,
            "omitted_reference_count": omitted_reference_count,
            "valid_reference_count": valid_scores.len(),
            "mean_cosine_similarity": reference_mean,
            "max_cosine_similarity": reference_max,
            "by_role": role_scores,
            "references": reference_scores
        },
        "limitations": [
            "Cosine similarity is not a calibrated probability or an aesthetic quality score.",
            "A high reference similarity can indicate visual resemblance but cannot prove identity preservation or correct composition.",
            "Prompt alignment uses at most the first 500 characters supported by the local sidecar.",
            "Reference comparison evaluates at most the first 8 paths supplied by the generation job."
        ]
    }))
}

fn split_prompt_criteria(prompt: &str) -> Vec<String> {
    let mut criteria = Vec::new();
    for part in prompt.split(|character| matches!(character, ',' | ';' | '\n' | '\r')) {
        let normalized = part.split_whitespace().collect::<Vec<_>>().join(" ");
        if normalized.chars().count() < 4 {
            continue;
        }
        let criterion = normalized.chars().take(500).collect::<String>();
        if !criteria.iter().any(|existing| existing == &criterion) {
            criteria.push(criterion);
        }
        if criteria.len() == 12 {
            break;
        }
    }
    criteria
}

fn cosine_distance(left: &[f32], right: &[f32]) -> f32 {
    1.0 - left
        .iter()
        .zip(right)
        .map(|(a, b)| a * b)
        .sum::<f32>()
        .clamp(-1.0, 1.0)
}

#[cfg(test)]
mod reference_selection_tests {
    use super::{
        ReferenceCandidate, bounded_reference_count, infer_reference_role,
        select_diverse_references, split_prompt_criteria, summarize_reference_roles,
    };

    #[test]
    fn splits_prompt_into_unique_bounded_criteria() {
        let criteria = split_prompt_criteria(
            "a red fox in a forest, soft cinematic lighting; detailed fur, soft cinematic lighting",
        );
        assert_eq!(criteria.len(), 3);
        assert_eq!(criteria[0], "a red fox in a forest");
        assert_eq!(criteria[1], "soft cinematic lighting");
        assert_eq!(criteria[2], "detailed fur");
    }

    #[test]
    fn caps_prompt_criteria_at_twelve() {
        let prompt = (0..20)
            .map(|index| format!("visual criterion {index}"))
            .collect::<Vec<_>>()
            .join(", ");
        assert_eq!(split_prompt_criteria(&prompt).len(), 12);
    }

    #[test]
    fn bounds_reference_evaluation_without_rejecting_extra_paths() {
        let paths = (0..9)
            .map(|index| format!("reference-{index}.png"))
            .collect::<Vec<_>>();
        let selected_count = bounded_reference_count(paths.len());
        assert_eq!(selected_count, 8);
        assert_eq!(paths[selected_count - 1], "reference-7.png");
        assert_eq!(paths.len() - selected_count, 1);
    }

    #[test]
    fn summarizes_reference_similarity_by_role() {
        let report = summarize_reference_roles(&[
            serde_json::json!({"role":"subject","similarity":0.8}),
            serde_json::json!({"role":"subject","similarity":0.6}),
            serde_json::json!({"role":"style","similarity":0.9}),
            serde_json::json!({"role":"composition","error":"offline"}),
        ]);
        assert_eq!(report["subject"]["count"], 2);
        assert!(
            (report["subject"]["mean_cosine_similarity"]
                .as_f64()
                .unwrap()
                - 0.7)
                .abs()
                < 1e-6
        );
        assert_eq!(report["subject"]["max_cosine_similarity"], 0.8);
        assert_eq!(report["style"]["count"], 1);
        assert!(report["composition"].is_null());
    }

    #[test]
    fn assigns_role_from_relative_text_similarity() {
        let (role, _, margin) =
            infer_reference_role(&[1.0, 0.0], &[vec![1.0, 0.0], vec![0.0, 1.0]]);
        assert_eq!(role, "subject");
        assert!(margin > 0.9);
    }

    #[test]
    fn ambiguous_role_match_falls_back_to_general() {
        let (role, _, margin) =
            infer_reference_role(&[1.0, 0.0], &[vec![1.0, 0.0], vec![0.9999, 0.01]]);
        assert_eq!(role, "general");
        assert!(margin < 0.012);
    }

    #[test]
    fn prefers_relevant_but_visually_diverse_references() {
        let candidates = vec![
            ReferenceCandidate {
                path: "a.png".into(),
                similarity: 0.96,
                cluster_id: Some(1),
                vector: vec![1.0, 0.0, 0.0],
                inferred_role: "subject".into(),
                role_similarity: 0.3,
                role_margin: 0.04,
            },
            ReferenceCandidate {
                path: "near_duplicate.png".into(),
                similarity: 0.95,
                cluster_id: Some(1),
                vector: vec![0.999, 0.02, 0.0],
                inferred_role: "style".into(),
                role_similarity: 0.3,
                role_margin: 0.03,
            },
            ReferenceCandidate {
                path: "different_view.png".into(),
                similarity: 0.82,
                cluster_id: Some(2),
                vector: vec![0.0, 1.0, 0.0],
                inferred_role: "composition".into(),
                role_similarity: 0.3,
                role_margin: 0.02,
            },
        ];
        let selected = select_diverse_references(&candidates, 2);
        assert_eq!(selected.len(), 2);
        assert_eq!(selected[0]["path"], "a.png");
        assert_eq!(selected[1]["path"], "different_view.png");
        assert_eq!(
            selected[1]["diversity_strategy"],
            "maximal_marginal_relevance"
        );
    }

    #[test]
    fn keeps_relevance_when_only_one_cluster_is_available() {
        let candidates = vec![
            ReferenceCandidate {
                path: "best.png".into(),
                similarity: 0.96,
                cluster_id: Some(1),
                vector: vec![1.0, 0.0],
                inferred_role: "subject".into(),
                role_similarity: 0.3,
                role_margin: 0.04,
            },
            ReferenceCandidate {
                path: "second.png".into(),
                similarity: 0.91,
                cluster_id: Some(1),
                vector: vec![0.8, 0.6],
                inferred_role: "general".into(),
                role_similarity: 0.3,
                role_margin: 0.005,
            },
        ];
        let selected = select_diverse_references(&candidates, 2);
        assert_eq!(selected[0]["path"], "best.png");
        assert_eq!(selected[1]["path"], "second.png");
        assert_eq!(selected[1]["same_cluster_as_previous"], true);
    }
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
        return Err(ApiError::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            format!(
                "Only {} images received valid MobileCLIP embeddings; at least {requested} are needed",
                embedded.len()
            ),
        ));
    }
    let mut report = cluster_embeddings(&embedded, requested);
    report["source_image_count"] = json!(count);
    report["failed_count"] = json!(errors.len());
    report["errors"] = json!(errors);
    report["label_status"] = json!("unreviewed");
    report["created_at"] = json!(hana::data::versioning::unix_timestamp());
    let memory_items = embedded.iter().map(|image| {
        let assignment = report["assignments"].as_array().and_then(|items| items.iter().find(|item| item["path"] == image.path));
        json!({"path":image.path,"embedding":image.vector,"cluster_id":assignment.and_then(|item| item["cluster_id"].as_u64()),"model":"MobileCLIP-S0","updated_at":hana::data::versioning::unix_timestamp()})
    }).collect::<Vec<_>>();
    let memory_path = state.root.join(MEMORY_REL);
    if let Some(parent) = memory_path.parent() {
        fs::create_dir_all(parent).map_err(ApiError::internal)?;
    }
    let mut memory = fs::read(&memory_path)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
        .unwrap_or_else(|| json!({"schema_version":1,"model":"MobileCLIP-S0","embedding_dim":EMBEDDING_DIM,"items":[]}));
    let items = memory["items"]
        .as_array_mut()
        .ok_or_else(|| ApiError::internal("Invalid image memory index"))?;
    for item in memory_items {
        if let Some(existing) = items
            .iter_mut()
            .find(|existing| existing["path"] == item["path"])
        {
            *existing = item;
        } else {
            items.push(item);
        }
    }
    fs::write(
        &memory_path,
        serde_json::to_vec_pretty(&memory).map_err(ApiError::internal)?,
    )
    .map_err(ApiError::internal)?;
    let report_path = state.root.join(REPORT_REL);
    if let Some(parent) = report_path.parent() {
        fs::create_dir_all(parent).map_err(ApiError::internal)?;
    }
    fs::write(
        &report_path,
        serde_json::to_vec_pretty(&report).map_err(ApiError::internal)?,
    )
    .map_err(ApiError::internal)?;
    Ok(Json(
        json!({"report_path": REPORT_REL, "memory_path": MEMORY_REL, "memory_count":memory["items"].as_array().map(Vec::len).unwrap_or(0), "report": report}),
    ))
}

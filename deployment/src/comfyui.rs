//! Local-only ComfyUI adapter. Workflow graphs remain user supplied because
//! checkpoint/node layouts differ between ComfyUI installations.

use std::fs;
use std::path::{Component, Path};
use std::time::Duration;

use axum::extract::{Path as AxumPath, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use reqwest::Url;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::{ApiError, AppState};

const MAX_REFERENCE_BYTES: usize = 16 * 1024 * 1024;
const OUTPUTS_REL: &str = "reports/images/comfyui/outputs";

fn base_url() -> Result<Url, ApiError> {
    let raw =
        std::env::var("HANA_COMFYUI_URL").unwrap_or_else(|_| "http://127.0.0.1:8188".to_string());
    let url = Url::parse(&raw)
        .map_err(|error| ApiError::bad_request(format!("Invalid HANA_COMFYUI_URL: {error}")))?;
    let host = url.host_str().unwrap_or_default();
    let loopback = matches!(host, "localhost" | "127.0.0.1" | "::1" | "[::1]");
    if !loopback
        || !matches!(url.scheme(), "http" | "https")
        || !url.username().is_empty()
        || url.password().is_some()
    {
        return Err(ApiError::bad_request(
            "ComfyUI adapter is local-only: HANA_COMFYUI_URL must use localhost, 127.0.0.1 or ::1 without embedded credentials",
        ));
    }
    Ok(url)
}

fn client() -> Result<reqwest::Client, ApiError> {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(3))
        .timeout(Duration::from_secs(30))
        .build()
        .map_err(ApiError::internal)
}

fn endpoint(base: &Url, path: &str) -> Result<Url, ApiError> {
    base.join(path).map_err(ApiError::internal)
}

/// GET /api/images/comfyui/status
pub async fn status() -> Json<Value> {
    let url = match base_url() {
        Ok(url) => url,
        Err(error) => {
            return Json(
                json!({"configured": false, "online": false, "error": error.to_string(), "privacy": "local_only"}),
            );
        }
    };
    let result = async {
        let client = client()?;
        let stats_url = endpoint(&url, "system_stats")?;
        let response = client.get(stats_url).send().await.map_err(|error| {
            ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                format!("ComfyUI is not reachable: {error}"),
            )
        })?;
        if !response.status().is_success() {
            return Err(ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                format!("ComfyUI returned HTTP {}", response.status()),
            ));
        }
        let stats = response.json::<Value>().await.map_err(ApiError::internal)?;
        Ok::<Value, ApiError>(stats)
    }
    .await;
    match result {
        Ok(stats) => Json(
            json!({"configured": true, "online": true, "base_url": url.as_str(), "privacy": "local_only", "system_stats": stats}),
        ),
        Err(error) => Json(
            json!({"configured": true, "online": false, "base_url": url.as_str(), "privacy": "local_only", "error": error.to_string()}),
        ),
    }
}

#[derive(Debug, Deserialize)]
pub struct GenerateRequest {
    /// ComfyUI API-format workflow graph exported from its UI.
    pub workflow: Value,
    pub prompt: Option<String>,
    pub prompt_node_id: Option<String>,
    pub prompt_input: Option<String>,
    pub negative_prompt: Option<String>,
    pub negative_prompt_node_id: Option<String>,
    pub negative_prompt_input: Option<String>,
    pub seed: Option<u64>,
    pub seed_node_id: Option<String>,
    pub seed_input: Option<String>,
    /// Workspace-relative image path. Only Hana's image inbox or labeled image dataset is accepted.
    pub reference_path: Option<String>,
    pub image_node_id: Option<String>,
    pub image_input: Option<String>,
    /// Natural-language description used to retrieve matching images from MobileCLIP memory.
    pub reference_query: Option<String>,
    /// Comma-separated LoadImage node IDs, one per automatically selected reference.
    pub reference_node_ids: Option<Vec<String>>,
    pub reference_limit: Option<usize>,
    /// Optional explicit IP-Adapter graph mapping for true multi-image conditioning.
    pub multi_reference_graph: Option<MultiReferenceGraph>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct MultiReferenceGraph {
    /// One IP-Adapter node ID per selected LoadImage node, in matching order.
    pub adapter_node_ids: Vec<String>,
    /// The sampler (or downstream model consumer) whose `model` input is replaced by the final adapter.
    pub sampler_node_id: String,
    #[serde(default = "default_model_key")]
    pub model_input_key: String,
    #[serde(default = "default_image_key")]
    pub image_input_key: String,
    #[serde(default)]
    pub model_output_index: usize,
    /// Semantic role for each reference: subject, style, composition, color, detail, general.
    #[serde(default)]
    pub reference_roles: Vec<String>,
    /// Optional explicit weight per reference. Overrides role presets.
    #[serde(default)]
    pub adapter_weights: Vec<f32>,
    #[serde(default = "default_weight_key")]
    pub weight_input_key: String,
}

fn default_model_key() -> String {
    "model".to_string()
}
fn default_image_key() -> String {
    "image".to_string()
}
fn default_weight_key() -> String {
    "weight".to_string()
}

fn role_weight(role: &str) -> Option<f32> {
    match role.trim().to_ascii_lowercase().as_str() {
        "subject" | "identity" => Some(1.0),
        "style" => Some(0.72),
        "composition" => Some(0.62),
        "color" => Some(0.52),
        "detail" => Some(0.42),
        "general" => Some(0.65),
        _ => None,
    }
}

fn wire_multi_reference_graph(
    workflow: &mut Value,
    load_image_node_ids: &[String],
    graph: &MultiReferenceGraph,
) -> Result<(), ApiError> {
    if load_image_node_ids.is_empty()
        || graph.adapter_node_ids.len() != load_image_node_ids.len()
        || graph.adapter_node_ids.len() > 8
    {
        return Err(ApiError::bad_request(
            "Each selected reference must map to exactly one IP-Adapter node",
        ));
    }
    if graph.model_output_index > 16 {
        return Err(ApiError::bad_request(
            "model_output_index must be between 0 and 16",
        ));
    }
    if !graph.reference_roles.is_empty() && graph.reference_roles.len() != load_image_node_ids.len()
    {
        return Err(ApiError::bad_request(
            "reference_roles must have exactly one role per selected reference",
        ));
    }
    if !graph.adapter_weights.is_empty() && graph.adapter_weights.len() != load_image_node_ids.len()
    {
        return Err(ApiError::bad_request(
            "adapter_weights must have exactly one weight per selected reference",
        ));
    }
    if graph
        .adapter_weights
        .iter()
        .any(|weight| !weight.is_finite() || !(0.0..=2.0).contains(weight))
    {
        return Err(ApiError::bad_request(
            "IP-Adapter weights must be finite values between 0.0 and 2.0",
        ));
    }
    let resolved_weights = if graph.adapter_weights.is_empty() {
        if graph.reference_roles.is_empty() {
            vec![0.65; load_image_node_ids.len()]
        } else {
            graph
                .reference_roles
                .iter()
                .map(|role| {
                    role_weight(role).ok_or_else(|| {
                        ApiError::bad_request(format!("Unsupported reference role '{role}'"))
                    })
                })
                .collect::<Result<Vec<_>, _>>()?
        }
    } else {
        for role in &graph.reference_roles {
            if role_weight(role).is_none() {
                return Err(ApiError::bad_request(format!(
                    "Unsupported reference role '{role}'"
                )));
            }
        }
        graph.adapter_weights.clone()
    };
    let mut unique = std::collections::HashSet::new();
    for id in load_image_node_ids
        .iter()
        .chain(graph.adapter_node_ids.iter())
        .chain(std::iter::once(&graph.sampler_node_id))
    {
        if id.is_empty() || id.len() > 64 || !unique.insert(id.as_str()) {
            return Err(ApiError::bad_request(
                "LoadImage, IP-Adapter and sampler node IDs must be non-empty, unique and at most 64 characters",
            ));
        }
    }
    let sampler_inputs = workflow
        .get(&graph.sampler_node_id)
        .and_then(Value::as_object)
        .and_then(|node| node.get("inputs"))
        .and_then(Value::as_object)
        .ok_or_else(|| ApiError::bad_request("Sampler node or its inputs object was not found"))?;
    let original_model_link = sampler_inputs
        .get(&graph.model_input_key)
        .and_then(Value::as_array)
        .filter(|link| link.len() == 2 && link[0].is_string() && link[1].as_u64().is_some())
        .cloned()
        .ok_or_else(|| {
            ApiError::bad_request(
                "Sampler model input must be an existing ComfyUI link [node_id, output_index]",
            )
        })?;

    for (index, (load_id, adapter_id)) in load_image_node_ids
        .iter()
        .zip(&graph.adapter_node_ids)
        .enumerate()
    {
        let load_node = workflow
            .get(load_id)
            .and_then(Value::as_object)
            .ok_or_else(|| {
                ApiError::bad_request(format!("LoadImage node '{load_id}' was not found"))
            })?;
        if load_node.get("class_type").and_then(Value::as_str) != Some("LoadImage") {
            return Err(ApiError::bad_request(format!(
                "Node '{load_id}' is not a LoadImage node"
            )));
        }
        let adapter_node = workflow
            .get(adapter_id)
            .and_then(Value::as_object)
            .ok_or_else(|| {
                ApiError::bad_request(format!("IP-Adapter node '{adapter_id}' was not found"))
            })?;
        let class_type = adapter_node
            .get("class_type")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if !class_type.to_ascii_lowercase().contains("ipadapter") {
            return Err(ApiError::bad_request(format!(
                "Node '{adapter_id}' is not an IP-Adapter node (class_type: '{class_type}')"
            )));
        }
        let adapter_inputs = adapter_node
            .get("inputs")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                ApiError::bad_request(format!(
                    "IP-Adapter node '{adapter_id}' has no inputs object"
                ))
            })?;
        if !adapter_inputs.contains_key(&graph.model_input_key)
            || !adapter_inputs.contains_key(&graph.image_input_key)
        {
            return Err(ApiError::bad_request(format!(
                "IP-Adapter node '{adapter_id}' must contain '{}' and '{}' inputs",
                graph.model_input_key, graph.image_input_key
            )));
        }
        if !graph.weight_input_key.is_empty()
            && !adapter_inputs.contains_key(&graph.weight_input_key)
        {
            return Err(ApiError::bad_request(format!(
                "IP-Adapter node '{adapter_id}' does not contain weight input '{}'",
                graph.weight_input_key
            )));
        }
        let model_link = if index == 0 {
            json!(original_model_link)
        } else {
            json!([graph.adapter_node_ids[index - 1], graph.model_output_index])
        };
        patch_node_input(workflow, adapter_id, &graph.model_input_key, model_link)?;
        patch_node_input(
            workflow,
            adapter_id,
            &graph.image_input_key,
            json!([load_id, 0]),
        )?;
        if !graph.weight_input_key.is_empty() {
            patch_node_input(
                workflow,
                adapter_id,
                &graph.weight_input_key,
                json!(resolved_weights[index]),
            )?;
        }
    }
    let last_adapter = graph
        .adapter_node_ids
        .last()
        .expect("non-empty adapter chain");
    patch_node_input(
        workflow,
        &graph.sampler_node_id,
        &graph.model_input_key,
        json!([last_adapter, graph.model_output_index]),
    )?;
    Ok(())
}

fn patch_node_input(
    workflow: &mut Value,
    node_id: &str,
    input: &str,
    value: Value,
) -> Result<(), ApiError> {
    if node_id.is_empty() || node_id.len() > 64 || input.is_empty() || input.len() > 64 {
        return Err(ApiError::bad_request(
            "Workflow node and input names must contain 1-64 characters",
        ));
    }
    let inputs = workflow
        .get_mut(node_id)
        .and_then(Value::as_object_mut)
        .and_then(|node| node.get_mut("inputs"))
        .and_then(Value::as_object_mut)
        .ok_or_else(|| {
            ApiError::bad_request(format!(
                "Workflow node '{node_id}' or its inputs object was not found"
            ))
        })?;
    if !inputs.contains_key(input) {
        return Err(ApiError::bad_request(format!(
            "Input '{input}' does not exist on workflow node '{node_id}'"
        )));
    }
    inputs.insert(input.to_string(), value);
    Ok(())
}

fn safe_reference_path(raw: &str) -> Result<String, ApiError> {
    let path = Path::new(raw);
    if raw.trim().is_empty()
        || path.is_absolute()
        || !path
            .components()
            .all(|part| matches!(part, Component::Normal(_) | Component::CurDir))
    {
        return Err(ApiError::bad_request(
            "reference_path must be a safe workspace-relative image path",
        ));
    }
    let normalized = raw.replace('\\', "/");
    if !(normalized.starts_with("data/raw/images/uploads/")
        || normalized.starts_with("data/raw/images/shapes/"))
    {
        return Err(ApiError::bad_request(
            "reference_path must point inside Hana's image inbox or labeled image dataset",
        ));
    }
    Ok(normalized)
}

/// POST /api/images/comfyui/generate — queue a local ComfyUI workflow.
/// Image-to-image workflows use `reference_path` plus a LoadImage node mapping.
pub async fn generate(
    State(state): State<AppState>,
    Json(payload): Json<GenerateRequest>,
) -> Result<Json<Value>, ApiError> {
    let mut workflow = payload.workflow;
    if !workflow.is_object()
        || workflow
            .as_object()
            .is_some_and(|nodes| nodes.is_empty() || nodes.len() > 2_000)
    {
        return Err(ApiError::bad_request(
            "workflow must be a non-empty ComfyUI API graph with at most 2000 nodes",
        ));
    }
    if let Some(query) = payload
        .reference_query
        .as_deref()
        .filter(|value| !value.trim().is_empty())
    {
        if query.len() > 2_000 {
            return Err(ApiError::bad_request(
                "reference_query must be at most 2000 bytes",
            ));
        }
        let requested = payload
            .reference_limit
            .unwrap_or(
                payload
                    .reference_node_ids
                    .as_ref()
                    .map(Vec::len)
                    .unwrap_or(0),
            )
            .clamp(1, 8);
        if payload
            .reference_node_ids
            .as_ref()
            .map(Vec::len)
            .unwrap_or(0)
            < requested
        {
            return Err(ApiError::bad_request(
                "Automatic multi-reference generation requires at least one LoadImage node ID per selected reference",
            ));
        }
        if let Some(graph) = payload.multi_reference_graph.as_ref() {
            if graph.adapter_node_ids.len() != requested {
                return Err(ApiError::bad_request(
                    "multi_reference_graph.adapter_node_ids must contain exactly reference_limit node IDs",
                ));
            }
            if (!graph.reference_roles.is_empty() && graph.reference_roles.len() != requested)
                || (!graph.adapter_weights.is_empty() && graph.adapter_weights.len() != requested)
            {
                return Err(ApiError::bad_request(
                    "Each reference role and explicit weight list must match reference_limit",
                ));
            }
            if graph
                .adapter_weights
                .iter()
                .any(|weight| !weight.is_finite() || !(0.0..=2.0).contains(weight))
            {
                return Err(ApiError::bad_request(
                    "IP-Adapter weights must be finite values between 0.0 and 2.0",
                ));
            }
            for role in &graph.reference_roles {
                if role_weight(role).is_none() {
                    return Err(ApiError::bad_request(format!(
                        "Unsupported reference role '{role}'"
                    )));
                }
            }
        }
    } else if payload.multi_reference_graph.is_some() {
        return Err(ApiError::bad_request(
            "multi_reference_graph requires reference_query so MobileCLIP can select the reference images",
        ));
    }
    if let Some(prompt) = payload.prompt.as_deref() {
        if prompt.len() > 8_000 {
            return Err(ApiError::bad_request("prompt must be at most 8000 bytes"));
        }
        patch_node_input(
            &mut workflow,
            payload.prompt_node_id.as_deref().unwrap_or(""),
            payload.prompt_input.as_deref().unwrap_or("text"),
            json!(prompt),
        )?;
    }
    if let Some(prompt) = payload.negative_prompt.as_deref() {
        if prompt.len() > 4_000 {
            return Err(ApiError::bad_request(
                "negative_prompt must be at most 4000 bytes",
            ));
        }
        patch_node_input(
            &mut workflow,
            payload.negative_prompt_node_id.as_deref().unwrap_or(""),
            payload.negative_prompt_input.as_deref().unwrap_or("text"),
            json!(prompt),
        )?;
    }
    if let Some(seed) = payload.seed {
        patch_node_input(
            &mut workflow,
            payload.seed_node_id.as_deref().unwrap_or(""),
            payload.seed_input.as_deref().unwrap_or("seed"),
            json!(seed),
        )?;
    }

    let base = base_url()?;
    let client = client()?;
    let mut reference_uploaded = None;
    let mut reference_set = Vec::new();
    let mut automatic_load_node_ids = Vec::new();
    if let Some(raw_path) = payload.reference_path.as_deref() {
        let relative = safe_reference_path(raw_path)?;
        let path = state.root.join(&relative);
        let bytes = fs::read(&path).map_err(|error| {
            if error.kind() == std::io::ErrorKind::NotFound {
                ApiError::new(StatusCode::NOT_FOUND, "Reference image was not found")
            } else {
                ApiError::internal(error)
            }
        })?;
        if bytes.is_empty() || bytes.len() > MAX_REFERENCE_BYTES {
            return Err(ApiError::new(
                StatusCode::PAYLOAD_TOO_LARGE,
                "Reference image must be between 1 byte and 16 MiB",
            ));
        }
        let extension = path
            .extension()
            .and_then(|value| value.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let mime = match extension.as_str() {
            "png" => "image/png",
            "jpg" | "jpeg" => "image/jpeg",
            "bmp" => "image/bmp",
            _ => {
                return Err(ApiError::bad_request(
                    "ComfyUI reference upload supports PNG/JPEG/BMP only",
                ));
            }
        };
        let filename = path
            .file_name()
            .and_then(|value| value.to_str())
            .unwrap_or("reference.png")
            .to_string();
        // Build multipart manually to avoid a MIME database/build-script dependency.
        let boundary = format!("----hana-{}", hana::data::versioning::unix_timestamp());
        let mut multipart = Vec::with_capacity(bytes.len() + 512);
        multipart.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{filename}\"\r\nContent-Type: {mime}\r\n\r\n").as_bytes());
        multipart.extend_from_slice(&bytes);
        multipart.extend_from_slice(format!("\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"type\"\r\n\r\ninput\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n--{boundary}--\r\n").as_bytes());
        let response = client
            .post(endpoint(&base, "upload/image")?)
            .header(
                reqwest::header::CONTENT_TYPE,
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(multipart)
            .send()
            .await
            .map_err(|error| {
                ApiError::new(
                    StatusCode::SERVICE_UNAVAILABLE,
                    format!("Cannot upload reference image to local ComfyUI: {error}"),
                )
            })?;
        if !response.status().is_success() {
            return Err(ApiError::new(
                StatusCode::BAD_GATEWAY,
                format!(
                    "ComfyUI reference upload failed with HTTP {}",
                    response.status()
                ),
            ));
        }
        let uploaded: Value = response.json().await.map_err(ApiError::internal)?;
        let image_name = uploaded["name"]
            .as_str()
            .ok_or_else(|| {
                ApiError::new(
                    StatusCode::BAD_GATEWAY,
                    "ComfyUI upload response did not contain image name",
                )
            })?
            .to_string();
        patch_node_input(
            &mut workflow,
            payload.image_node_id.as_deref().unwrap_or(""),
            payload.image_input.as_deref().unwrap_or("image"),
            json!(image_name),
        )?;
        reference_uploaded = Some(json!({"source_path": relative, "comfyui_name": image_name}));
        reference_set.push(reference_uploaded.clone().unwrap_or(Value::Null));
    }

    if let Some(query) = payload
        .reference_query
        .as_deref()
        .filter(|value| !value.trim().is_empty())
    {
        let node_ids = payload.reference_node_ids.as_deref().unwrap_or_default();
        let limit = payload
            .reference_limit
            .unwrap_or(node_ids.len())
            .clamp(1, 8);
        if node_ids.is_empty() || node_ids.len() < limit {
            return Err(ApiError::bad_request(
                "Automatic multi-reference generation requires at least one LoadImage node ID per selected reference",
            ));
        }
        let selected =
            super::mobileclip::select_memory_references(&state.root, query, limit).await?;
        for (index, reference) in selected.iter().enumerate() {
            let relative = reference["path"]
                .as_str()
                .ok_or_else(|| ApiError::internal("Invalid MobileCLIP memory path"))?;
            let safe_relative = safe_reference_path(relative)?;
            let path = state.root.join(&safe_relative);
            let bytes = fs::read(&path).map_err(ApiError::internal)?;
            if bytes.is_empty() || bytes.len() > MAX_REFERENCE_BYTES {
                return Err(ApiError::new(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    format!("Selected reference {safe_relative} exceeds the 16 MiB limit"),
                ));
            }
            let extension = path
                .extension()
                .and_then(|value| value.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let mime = match extension.as_str() {
                "png" => "image/png",
                "jpg" | "jpeg" => "image/jpeg",
                "bmp" => "image/bmp",
                _ => {
                    return Err(ApiError::bad_request(format!(
                        "Unsupported selected reference image: {safe_relative}"
                    )));
                }
            };
            let filename = path
                .file_name()
                .and_then(|value| value.to_str())
                .unwrap_or("reference.png");
            let boundary = format!(
                "----hana-ref-{}-{index}",
                hana::data::versioning::unix_timestamp()
            );
            let mut multipart = Vec::with_capacity(bytes.len() + 512);
            multipart.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{filename}\"\r\nContent-Type: {mime}\r\n\r\n").as_bytes());
            multipart.extend_from_slice(&bytes);
            multipart.extend_from_slice(format!("\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"type\"\r\n\r\ninput\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\nfalse\r\n--{boundary}--\r\n").as_bytes());
            let response = client
                .post(endpoint(&base, "upload/image")?)
                .header(
                    reqwest::header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(multipart)
                .send()
                .await
                .map_err(|error| {
                    ApiError::new(
                        StatusCode::SERVICE_UNAVAILABLE,
                        format!("Cannot upload selected MobileCLIP reference: {error}"),
                    )
                })?;
            if !response.status().is_success() {
                return Err(ApiError::new(
                    StatusCode::BAD_GATEWAY,
                    format!(
                        "ComfyUI reference upload failed with HTTP {}",
                        response.status()
                    ),
                ));
            }
            let uploaded: Value = response.json().await.map_err(ApiError::internal)?;
            let image_name = uploaded["name"].as_str().ok_or_else(|| {
                ApiError::new(
                    StatusCode::BAD_GATEWAY,
                    "ComfyUI upload response did not contain image name",
                )
            })?;
            patch_node_input(&mut workflow, &node_ids[index], "image", json!(image_name))?;
            automatic_load_node_ids.push(node_ids[index].clone());
            reference_set.push(json!({"source_path":safe_relative,"comfyui_name":image_name,"similarity":reference["similarity"],"cluster_id":reference["cluster_id"],"selection_rank":reference["selection_rank"],"redundancy":reference["redundancy"],"diversity_strategy":reference["diversity_strategy"],"same_cluster_as_previous":reference["same_cluster_as_previous"],"inferred_role":reference["inferred_role"],"role_similarity":reference["role_similarity"],"role_margin":reference["role_margin"],"role_inference":reference["role_inference"],"load_image_node":node_ids[index]}));
        }
    }

    if let Some(graph) = payload.multi_reference_graph.as_ref() {
        let mut resolved_graph = graph.clone();
        let automatic_references = reference_set
            .iter()
            .filter(|item| item.get("load_image_node").is_some())
            .cloned()
            .collect::<Vec<_>>();
        if resolved_graph.reference_roles.is_empty() && !automatic_references.is_empty() {
            resolved_graph.reference_roles = automatic_references
                .iter()
                .map(|item| {
                    item["inferred_role"]
                        .as_str()
                        .unwrap_or("general")
                        .to_string()
                })
                .collect();
        }
        wire_multi_reference_graph(&mut workflow, &automatic_load_node_ids, &resolved_graph)?;
        for (index, reference) in automatic_references.into_iter().enumerate() {
            let role = resolved_graph
                .reference_roles
                .get(index)
                .map(String::as_str)
                .unwrap_or("general");
            let weight = resolved_graph
                .adapter_weights
                .get(index)
                .copied()
                .or_else(|| {
                    resolved_graph
                        .reference_roles
                        .get(index)
                        .and_then(|value| role_weight(value))
                })
                .unwrap_or(0.65);
            if let Some(item) = reference_set
                .iter_mut()
                .find(|item| item["load_image_node"] == reference["load_image_node"])
            {
                if let Some(object) = item.as_object_mut() {
                    object.insert("role".into(), json!(role));
                    object.insert("adapter_weight".into(), json!(weight));
                    object.insert(
                        "adapter_node".into(),
                        json!(resolved_graph.adapter_node_ids[index]),
                    );
                }
            }
        }
    }

    let response = client
        .post(endpoint(&base, "prompt")?)
        .json(&json!({"prompt": workflow}))
        .send()
        .await
        .map_err(|error| {
            ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                format!("Cannot queue workflow in local ComfyUI: {error}"),
            )
        })?;
    if !response.status().is_success() {
        return Err(ApiError::new(
            StatusCode::BAD_GATEWAY,
            format!("ComfyUI rejected workflow with HTTP {}", response.status()),
        ));
    }
    let queued: Value = response.json().await.map_err(ApiError::internal)?;
    let prompt_id = queued["prompt_id"].as_str().ok_or_else(|| {
        ApiError::new(
            StatusCode::BAD_GATEWAY,
            format!("ComfyUI did not return prompt_id: {queued}"),
        )
    })?;
    if prompt_id.is_empty()
        || prompt_id.len() > 128
        || !prompt_id
            .bytes()
            .all(|b| b.is_ascii_hexdigit() || b == b'-')
    {
        return Err(ApiError::new(
            StatusCode::BAD_GATEWAY,
            "ComfyUI returned an invalid prompt_id",
        ));
    }
    let jobs_dir = state.root.join("reports/images/comfyui/jobs");
    fs::create_dir_all(&jobs_dir).map_err(ApiError::internal)?;
    let job = json!({"prompt_id": prompt_id, "queued_at": hana::data::versioning::unix_timestamp(), "prompt": payload.prompt, "reference": reference_uploaded, "references": reference_set, "reference_query": payload.reference_query, "multi_reference_graph": payload.multi_reference_graph, "status": "queued", "privacy": "local_only"});
    fs::write(
        jobs_dir.join(format!("{prompt_id}.json")),
        serde_json::to_vec_pretty(&job).map_err(ApiError::internal)?,
    )
    .map_err(ApiError::internal)?;
    Ok(Json(
        json!({"queued": true, "prompt_id": prompt_id, "queue_number": queued["number"], "job_url": format!("/api/images/comfyui/jobs/{prompt_id}"), "reference": reference_uploaded, "references": reference_set, "multi_reference_conditioning": payload.multi_reference_graph.is_some(), "note": "Workflow queued on local ComfyUI. When multi_reference_graph is supplied, Hana chains the mapped IP-Adapter nodes into the sampler model input."}),
    ))
}

/// GET /api/images/comfyui/jobs/{prompt_id}; when complete, fetch and persist output images.
pub async fn job_status(
    State(state): State<AppState>,
    AxumPath(prompt_id): AxumPath<String>,
) -> Result<Json<Value>, ApiError> {
    if prompt_id.is_empty()
        || prompt_id.len() > 128
        || !prompt_id
            .bytes()
            .all(|b| b.is_ascii_hexdigit() || b == b'-')
    {
        return Err(ApiError::bad_request("Invalid ComfyUI prompt_id"));
    }
    let job_path = state
        .root
        .join("reports/images/comfyui/jobs")
        .join(format!("{prompt_id}.json"));
    if !job_path.is_file() {
        return Err(ApiError::new(
            StatusCode::NOT_FOUND,
            "ComfyUI job not found in Hana history",
        ));
    }
    let mut job_record: Value = fs::read(&job_path)
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .ok_or_else(|| ApiError::internal("ComfyUI job metadata is invalid"))?;
    let base = base_url()?;
    let client = client()?;
    let response = client
        .get(endpoint(&base, &format!("history/{prompt_id}"))?)
        .send()
        .await
        .map_err(|error| {
            ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                format!("Cannot read ComfyUI job history: {error}"),
            )
        })?;
    if !response.status().is_success() {
        return Err(ApiError::new(
            StatusCode::BAD_GATEWAY,
            format!("ComfyUI history returned HTTP {}", response.status()),
        ));
    }
    let history: Value = response.json().await.map_err(ApiError::internal)?;
    let job_history = history.get(&prompt_id).cloned().unwrap_or(Value::Null);
    let outputs = job_history.get("outputs").and_then(Value::as_object);
    let mut saved = Vec::new();
    if let Some(outputs) = outputs {
        let output_dir = state.root.join(OUTPUTS_REL);
        fs::create_dir_all(&output_dir).map_err(ApiError::internal)?;
        for (node_id, output) in outputs {
            if let Some(images) = output.get("images").and_then(Value::as_array) {
                for (index, image) in images.iter().enumerate() {
                    let filename = image["filename"].as_str().unwrap_or("");
                    let subfolder = image["subfolder"].as_str().unwrap_or("");
                    let kind = image["type"].as_str().unwrap_or("output");
                    if filename.is_empty()
                        || filename.contains('/')
                        || filename.contains('\\')
                        || subfolder.contains("..")
                        || subfolder.starts_with('/')
                        || !matches!(kind, "output" | "temp")
                    {
                        continue;
                    }
                    let bytes = client
                        .get(endpoint(&base, "view")?)
                        .query(&[
                            ("filename", filename),
                            ("subfolder", subfolder),
                            ("type", kind),
                        ])
                        .send()
                        .await
                        .map_err(|error| {
                            ApiError::new(
                                StatusCode::BAD_GATEWAY,
                                format!("Cannot fetch ComfyUI output: {error}"),
                            )
                        })?
                        .error_for_status()
                        .map_err(ApiError::internal)?
                        .bytes()
                        .await
                        .map_err(ApiError::internal)?;
                    if bytes.len() > 64 * 1024 * 1024 {
                        continue;
                    }
                    let decoded = image::load_from_memory(&bytes).map_err(|error| {
                        ApiError::new(
                            StatusCode::BAD_GATEWAY,
                            format!("ComfyUI returned an invalid image: {error}"),
                        )
                    })?;
                    let (width, height) = (decoded.width(), decoded.height());
                    if width < 16 || height < 16 || width > 16_384 || height > 16_384 {
                        continue;
                    }
                    let gray = decoded.to_luma8();
                    let mean = gray.pixels().map(|pixel| f64::from(pixel[0])).sum::<f64>()
                        / f64::from(width * height);
                    let variance = gray
                        .pixels()
                        .map(|pixel| {
                            let delta = f64::from(pixel[0]) - mean;
                            delta * delta
                        })
                        .sum::<f64>()
                        / f64::from(width * height);
                    let sha256 = format!("{:x}", Sha256::digest(&bytes));
                    let quality = json!({
                        "valid_image": true,
                        "dimensions_ok": true,
                        "width": width,
                        "height": height,
                        "bytes": bytes.len(),
                        "sha256": sha256,
                        "grayscale_variance": variance,
                        "visual_information_flag": if variance < 8.0 { "very_low_variance_possible_blank_or_flat_image" } else { "variance_detected" },
                        "automatic_acceptance": "structural_only",
                        "note": "Variance is a coarse signal, not a semantic or aesthetic quality score. Human/model review may still be needed."
                    });
                    let ext = Path::new(filename)
                        .extension()
                        .and_then(|value| value.to_str())
                        .unwrap_or("png")
                        .to_ascii_lowercase();
                    if !matches!(ext.as_str(), "png" | "jpg" | "jpeg" | "webp") {
                        continue;
                    }
                    let safe_node = node_id
                        .chars()
                        .filter(|ch| ch.is_ascii_alphanumeric())
                        .take(12)
                        .collect::<String>();
                    let saved_name = format!("{}-{}-{}.{}", prompt_id, safe_node, index, ext);
                    let target = output_dir.join(&saved_name);
                    if !target.is_file() {
                        fs::write(&target, &bytes).map_err(ApiError::internal)?;
                    }
                    saved.push(json!({"file": saved_name, "path": format!("{OUTPUTS_REL}/{saved_name}"), "url": format!("/api/images/comfyui/output/{saved_name}"), "quality": quality}));
                }
            }
        }
    }
    if !saved.is_empty() {
        let manifest_path = state
            .root
            .join("reports/images/comfyui/output-manifest.json");
        if let Some(parent) = manifest_path.parent() {
            fs::create_dir_all(parent).map_err(ApiError::internal)?;
        }
        let mut manifest = fs::read(&manifest_path)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
            .unwrap_or_else(|| json!({"items":[]}));
        let items = manifest["items"]
            .as_array_mut()
            .ok_or_else(|| ApiError::internal("Invalid ComfyUI output manifest"))?;
        for item in &saved {
            if !items
                .iter()
                .any(|existing| existing["file"] == item["file"])
            {
                items.push(json!({"prompt_id":prompt_id,"created_at":hana::data::versioning::unix_timestamp(),"file":item["file"],"path":item["path"],"url":item["url"],"quality":item["quality"]}));
            }
        }
        fs::write(
            manifest_path,
            serde_json::to_vec_pretty(&manifest).map_err(ApiError::internal)?,
        )
        .map_err(ApiError::internal)?;

        // Evaluate each saved output once. A missing/offline MobileCLIP sidecar is
        // recorded as an evaluation error and does not invalidate the generated image.
        if !job_record["image_evaluations"].is_object() {
            job_record["image_evaluations"] = json!({});
        }
        let prompt = job_record["prompt"]
            .as_str()
            .unwrap_or_default()
            .to_string();
        let reference_paths = job_record["references"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|item| item["source_path"].as_str().is_some())
            .cloned()
            .collect::<Vec<_>>();
        for item in &mut saved {
            let file = item["file"].as_str().unwrap_or_default().to_string();
            if file.is_empty() {
                continue;
            }
            let evaluation = if !job_record["image_evaluations"][&file].is_null() {
                job_record["image_evaluations"][&file].clone()
            } else if prompt.trim().is_empty() {
                json!({"status":"skipped","reason":"No prompt was stored with this legacy job"})
            } else {
                match super::mobileclip::evaluate_generated_image(
                    &state.root,
                    item["path"].as_str().unwrap_or_default(),
                    &prompt,
                    &reference_paths,
                )
                .await
                {
                    Ok(result) => result,
                    Err(error) => json!({"status":"unavailable","error":error.to_string()}),
                }
            };
            job_record["image_evaluations"][&file] = evaluation.clone();
            if let Some(object) = item.as_object_mut() {
                object.insert("evaluation".into(), evaluation);
            }
        }
        fs::write(
            &job_path,
            serde_json::to_vec_pretty(&job_record).map_err(ApiError::internal)?,
        )
        .map_err(ApiError::internal)?;
    }
    Ok(Json(
        json!({"prompt_id": prompt_id, "completed": !job_history.is_null() && outputs.is_some(), "history": job_history, "saved_outputs": saved, "note": "ComfyUI execution history is authoritative; saved_outputs are copied into Hana's local workspace."}),
    ))
}

pub async fn output_file(
    State(state): State<AppState>,
    AxumPath(file): AxumPath<String>,
) -> Result<Response, ApiError> {
    if file.is_empty()
        || file.len() > 180
        || file.contains('/')
        || file.contains('\\')
        || file.contains("..")
    {
        return Err(ApiError::bad_request("Invalid output file name"));
    }
    let path = state.root.join(OUTPUTS_REL).join(&file);
    let bytes = fs::read(path).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            ApiError::new(StatusCode::NOT_FOUND, "ComfyUI output image not found")
        } else {
            ApiError::internal(error)
        }
    })?;
    let content_type = match Path::new(&file)
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
        .as_str()
    {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        _ => return Err(ApiError::bad_request("Unsupported output image type")),
    };
    let mut response = bytes.into_response();
    response.headers_mut().insert(
        axum::http::header::CONTENT_TYPE,
        axum::http::HeaderValue::from_static(content_type),
    );
    response.headers_mut().insert(
        axum::http::header::CACHE_CONTROL,
        axum::http::HeaderValue::from_static("no-store"),
    );
    Ok(response)
}

#[cfg(test)]
mod multi_reference_tests {
    use super::{wire_multi_reference_graph, MultiReferenceGraph};
    use serde_json::json;

    #[test]
    fn chains_multiple_ip_adapters_between_base_model_and_sampler() {
        let mut workflow = json!({
            "1": {"class_type":"CheckpointLoaderSimple","inputs":{},"outputs":[{"type":"MODEL"}]},
            "10": {"class_type":"LoadImage","inputs":{"image":"a.png"},"outputs":[{"type":"IMAGE"}]},
            "11": {"class_type":"LoadImage","inputs":{"image":"b.png"},"outputs":[{"type":"IMAGE"}]},
            "20": {"class_type":"IPAdapter","inputs":{"model":["1",0],"ipadapter":["30",0],"image":["10",0],"weight":0.7},"outputs":[{"type":"MODEL"}]},
            "21": {"class_type":"IPAdapterAdvanced","inputs":{"model":["1",0],"ipadapter":["30",0],"image":["11",0],"weight":0.7},"outputs":[{"type":"MODEL"}]},
            "3": {"class_type":"KSampler","inputs":{"model":["1",0],"seed":42}}
        });
        let graph = MultiReferenceGraph {
            adapter_node_ids: vec!["20".into(), "21".into()],
            sampler_node_id: "3".into(),
            model_input_key: "model".into(),
            image_input_key: "image".into(),
            model_output_index: 0,
            reference_roles: vec!["subject".into(), "style".into()],
            adapter_weights: Vec::new(),
            weight_input_key: "weight".into(),
        };
        assert!(
            wire_multi_reference_graph(&mut workflow, &["10".into(), "11".into()], &graph).is_ok()
        );
        assert_eq!(workflow["20"]["inputs"]["model"], json!(["1", 0]));
        assert_eq!(workflow["20"]["inputs"]["image"], json!(["10", 0]));
        assert_eq!(workflow["21"]["inputs"]["model"], json!(["20", 0]));
        assert_eq!(workflow["21"]["inputs"]["image"], json!(["11", 0]));
        assert_eq!(workflow["20"]["inputs"]["weight"], json!(1.0));
        let second_weight = workflow["21"]["inputs"]["weight"].as_f64().unwrap();
        assert!((second_weight - 0.72).abs() < 1e-6);
        assert_eq!(workflow["3"]["inputs"]["model"], json!(["21", 0]));
        assert_eq!(workflow["3"]["inputs"]["seed"], json!(42));
    }

    #[test]
    fn refuses_non_ipadapter_nodes() {
        let mut workflow = json!({
            "1":{"class_type":"LoadImage","inputs":{"image":"a.png"}},
            "2":{"class_type":"SomeOtherNode","inputs":{"model":["4",0],"image":["1",0]}},
            "3":{"class_type":"KSampler","inputs":{"model":["4",0]}}
        });
        let graph = MultiReferenceGraph {
            adapter_node_ids: vec!["2".into()],
            sampler_node_id: "3".into(),
            model_input_key: "model".into(),
            image_input_key: "image".into(),
            model_output_index: 0,
            reference_roles: Vec::new(),
            adapter_weights: Vec::new(),
            weight_input_key: "weight".into(),
        };
        assert!(wire_multi_reference_graph(&mut workflow, &["1".into()], &graph).is_err());
    }
}

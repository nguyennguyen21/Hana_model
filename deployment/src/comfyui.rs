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
use serde::Deserialize;
use serde_json::{json, Value};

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
        return Err(ApiError::bad_request("ComfyUI adapter is local-only: HANA_COMFYUI_URL must use localhost, 127.0.0.1 or ::1 without embedded credentials"));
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
            )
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
    pub seed: Option<u64>,
    pub seed_node_id: Option<String>,
    pub seed_input: Option<String>,
    /// Workspace-relative image path. Only Hana's image inbox or labeled image dataset is accepted.
    pub reference_path: Option<String>,
    pub image_node_id: Option<String>,
    pub image_input: Option<String>,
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
                ))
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
    let job = json!({"prompt_id": prompt_id, "queued_at": hana::data::versioning::unix_timestamp(), "reference": reference_uploaded, "status": "queued", "privacy": "local_only"});
    fs::write(
        jobs_dir.join(format!("{prompt_id}.json")),
        serde_json::to_vec_pretty(&job).map_err(ApiError::internal)?,
    )
    .map_err(ApiError::internal)?;
    Ok(Json(
        json!({"queued": true, "prompt_id": prompt_id, "queue_number": queued["number"], "job_url": format!("/api/images/comfyui/jobs/{prompt_id}"), "reference": reference_uploaded, "note": "Workflow queued on the local ComfyUI service. The output becomes available through the job endpoint after ComfyUI finishes."}),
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
                    saved.push(json!({"file": saved_name, "path": format!("{OUTPUTS_REL}/{saved_name}"), "url": format!("/api/images/comfyui/output/{saved_name}")}));
                }
            }
        }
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

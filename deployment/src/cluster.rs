//! Persistent registry for remote Hana worker nodes.
//!
//! This module deliberately stops at authenticated node registration and
//! heartbeat reporting. It does not dispatch training jobs: remote execution
//! requires a separately versioned agent protocol, secure artifact transport,
//! leases and cancellation semantics.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::PathBuf;
use std::sync::Mutex;

use axum::extract::{Path as AxumPath, State};
use axum::http::{HeaderMap, StatusCode};
use axum::Json;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{constant_time_eq, unix_timestamp, ApiError, AppState};

pub const NODE_PROTOCOL_VERSION: u32 = 1;
const HEARTBEAT_TIMEOUT_SECONDS: u64 = 30;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeRecord {
    pub node_id: String,
    pub name: String,
    pub agent_version: String,
    pub protocol_version: u32,
    pub hardware: Value,
    pub status: String,
    pub current_job_id: Option<String>,
    pub registered_at: u64,
    pub last_heartbeat_at: u64,
    pub last_heartbeat_unix: u64,
}

struct RegistryState {
    path: PathBuf,
    nodes: BTreeMap<String, NodeRecord>,
}

/// One lock protects both the in-memory registry and its persistence path.
/// This keeps path changes and writes ordered when AppState is cloned.
pub struct NodeRegistry {
    state: Mutex<RegistryState>,
}

impl NodeRegistry {
    pub fn new(path: PathBuf) -> Self {
        let nodes = read_registry(&path);
        Self {
            state: Mutex::new(RegistryState { path, nodes }),
        }
    }

    pub fn set_path(&self, path: PathBuf) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.path == path {
            return;
        }
        state.nodes = read_registry(&path);
        state.path = path;
    }

    pub fn snapshot(&self) -> Vec<Value> {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let now = unix_timestamp();
        state
            .nodes
            .values()
            .map(|node| {
                let connected =
                    now.saturating_sub(node.last_heartbeat_unix) <= HEARTBEAT_TIMEOUT_SECONDS;
                json!({
                    "node_id": node.node_id,
                    "name": node.name,
                    "agent_version": node.agent_version,
                    "protocol_version": node.protocol_version,
                    "hardware": node.hardware,
                    "status": if connected { node.status.as_str() } else { "offline" },
                    "connection_state": if connected { "online" } else { "offline" },
                    "current_job_id": node.current_job_id,
                    "registered_at": node.registered_at,
                    "last_heartbeat_at": node.last_heartbeat_at,
                    "heartbeat_age_seconds": now.saturating_sub(node.last_heartbeat_unix),
                })
            })
            .collect()
    }

    pub fn register(&self, request: NodeRegistration) -> Result<NodeRecord, String> {
        validate_node_id(&request.node_id)?;
        validate_short_text("node name", &request.name, 100)?;
        validate_short_text("agent version", &request.agent_version, 64)?;
        if request.protocol_version != NODE_PROTOCOL_VERSION {
            return Err(format!(
                "Unsupported node protocol {}; server requires {}",
                request.protocol_version, NODE_PROTOCOL_VERSION
            ));
        }
        validate_hardware(&request.hardware)?;
        validate_status(&request.status)?;
        if let Some(job_id) = request.current_job_id.as_deref() {
            validate_short_text("current_job_id", job_id, 128)?;
        }

        let now = unix_timestamp();
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let registered_at = state
            .nodes
            .get(&request.node_id)
            .map(|existing| existing.registered_at)
            .unwrap_or(now);
        let record = NodeRecord {
            node_id: request.node_id.clone(),
            name: request.name,
            agent_version: request.agent_version,
            protocol_version: request.protocol_version,
            hardware: request.hardware,
            status: request.status,
            current_job_id: request.current_job_id,
            registered_at,
            last_heartbeat_at: now,
            last_heartbeat_unix: now,
        };
        state.nodes.insert(request.node_id, record.clone());
        persist_registry(&state)?;
        Ok(record)
    }

    pub fn heartbeat(&self, node_id: &str, request: NodeHeartbeat) -> Result<NodeRecord, String> {
        validate_node_id(node_id)?;
        validate_status(&request.status)?;
        if let Some(job_id) = request.current_job_id.as_deref() {
            validate_short_text("current_job_id", job_id, 128)?;
        }
        if let Some(hardware) = request.hardware.as_ref() {
            validate_hardware(hardware)?;
        }

        let now = unix_timestamp();
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let node = state
            .nodes
            .get_mut(node_id)
            .ok_or_else(|| "Node is not registered".to_string())?;
        node.status = request.status;
        node.current_job_id = request.current_job_id;
        if let Some(hardware) = request.hardware {
            node.hardware = hardware;
        }
        node.last_heartbeat_at = now;
        node.last_heartbeat_unix = now;
        let result = node.clone();
        persist_registry(&state)?;
        Ok(result)
    }

    pub fn remove(&self, node_id: &str) -> Result<bool, String> {
        validate_node_id(node_id)?;
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let removed = state.nodes.remove(node_id).is_some();
        if removed {
            persist_registry(&state)?;
        }
        Ok(removed)
    }

    pub fn preview(&self, request: SchedulePreviewRequest) -> Value {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let now = unix_timestamp();
        let mut eligible = Vec::new();
        let mut rejected = Vec::new();

        for node in state.nodes.values() {
            let age = now.saturating_sub(node.last_heartbeat_unix);
            let cores = node.hardware["logical_cores"].as_u64().unwrap_or(0);
            let memory = node.hardware["available_memory_mb"].as_u64().unwrap_or(0);
            let gpu_backend = node.hardware["gpu_backend_supported"]
                .as_bool()
                .unwrap_or(false);
            let reason = if age > HEARTBEAT_TIMEOUT_SECONDS {
                Some("heartbeat_timeout")
            } else if node.status != "idle" {
                Some("node_not_idle")
            } else if cores < request.required_cpu_cores {
                Some("insufficient_cpu")
            } else if memory < request.required_memory_mb {
                Some("insufficient_memory")
            } else if request.require_gpu_backend && !gpu_backend {
                Some("gpu_backend_unavailable")
            } else {
                None
            };

            if let Some(reason) = reason {
                rejected.push(json!({ "node_id": node.node_id, "reason": reason }));
            } else {
                let cpu_ratio = cores as f64 / request.required_cpu_cores.max(1) as f64;
                let memory_ratio = memory as f64 / request.required_memory_mb.max(1) as f64;
                let score = cpu_ratio.min(8.0) * 0.35 + memory_ratio.min(8.0) * 0.65;
                eligible.push((score, node));
            }
        }

        eligible.sort_by(|a, b| b.0.total_cmp(&a.0));
        let selected = eligible.first().map(|(score, node)| {
            json!({
                "node_id": node.node_id,
                "name": node.name,
                "score": score,
                "hardware": node.hardware,
            })
        });
        json!({
            "mode": "preview_only",
            "dispatch_enabled": false,
            "workload": request.workload,
            "requirements": {
                "required_cpu_cores": request.required_cpu_cores,
                "required_memory_mb": request.required_memory_mb,
                "require_gpu_backend": request.require_gpu_backend,
            },
            "selected_node": selected,
            "eligible_node_count": eligible.len(),
            "rejected_nodes": rejected,
            "note": "This is a resource-fit preview only. No job was queued or dispatched.",
        })
    }
}

#[derive(Debug, Deserialize)]
pub struct NodeRegistration {
    pub node_id: String,
    pub name: String,
    pub agent_version: String,
    pub protocol_version: u32,
    pub hardware: Value,
    #[serde(default = "default_idle")]
    pub status: String,
    #[serde(default)]
    pub current_job_id: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct NodeHeartbeat {
    #[serde(default = "default_idle")]
    pub status: String,
    #[serde(default)]
    pub current_job_id: Option<String>,
    #[serde(default)]
    pub hardware: Option<Value>,
}

#[derive(Debug, Deserialize)]
pub struct SchedulePreviewRequest {
    pub workload: String,
    #[serde(default = "default_one")]
    pub required_cpu_cores: u64,
    #[serde(default)]
    pub required_memory_mb: u64,
    #[serde(default)]
    pub require_gpu_backend: bool,
}

fn default_idle() -> String {
    "idle".to_string()
}
fn default_one() -> u64 {
    1
}

fn read_registry(path: &PathBuf) -> BTreeMap<String, NodeRecord> {
    fs::read(path)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Vec<NodeRecord>>(&bytes).ok())
        .unwrap_or_default()
        .into_iter()
        .map(|node| (node.node_id.clone(), node))
        .collect()
}

fn persist_registry(state: &RegistryState) -> Result<(), String> {
    let parent = state.path.parent().ok_or("Invalid node registry path")?;
    fs::create_dir_all(parent)
        .map_err(|error| format!("Cannot create node registry directory: {error}"))?;
    let temporary = state.path.with_extension("json.tmp");
    let values: Vec<&NodeRecord> = state.nodes.values().collect();
    let bytes = serde_json::to_vec_pretty(&values).map_err(|error| error.to_string())?;
    fs::write(&temporary, bytes).map_err(|error| format!("Cannot write node registry: {error}"))?;
    fs::rename(&temporary, &state.path)
        .map_err(|error| format!("Cannot commit node registry: {error}"))
}

fn validate_node_id(value: &str) -> Result<(), String> {
    if !(3..=64).contains(&value.len())
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"-_".contains(&byte))
    {
        return Err("node_id must be 3-64 ASCII letters, digits, '-' or '_'".to_string());
    }
    Ok(())
}

fn validate_short_text(label: &str, value: &str, max: usize) -> Result<(), String> {
    if value.trim().is_empty() || value.len() > max || value.chars().any(char::is_control) {
        return Err(format!("Invalid {label}"));
    }
    Ok(())
}

fn validate_status(value: &str) -> Result<(), String> {
    if ["idle", "running", "error"].contains(&value) {
        Ok(())
    } else {
        Err("status must be idle, running or error".to_string())
    }
}

fn validate_hardware(value: &Value) -> Result<(), String> {
    let cores = value["logical_cores"].as_u64().unwrap_or(0);
    if cores == 0 || cores > 4096 {
        return Err("hardware.logical_cores must be between 1 and 4096".to_string());
    }
    if value["gpu_devices"]
        .as_array()
        .is_some_and(|items| items.len() > 16)
    {
        return Err("hardware.gpu_devices exceeds the 16-device limit".to_string());
    }
    Ok(())
}

fn authorize_node(headers: &HeaderMap) -> Result<(), ApiError> {
    let expected = env::var("HANA_NODE_TOKEN")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .ok_or_else(|| {
            ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "Node registration is disabled: HANA_NODE_TOKEN is not configured",
            )
        })?;
    let provided = headers
        .get("x-hana-node-token")
        .and_then(|value| value.to_str().ok());
    match provided {
        Some(value) if constant_time_eq(value.as_bytes(), expected.as_bytes()) => Ok(()),
        Some(_) => Err(ApiError::new(
            StatusCode::UNAUTHORIZED,
            "Invalid node token",
        )),
        None => Err(ApiError::new(
            StatusCode::UNAUTHORIZED,
            "Missing x-hana-node-token header",
        )),
    }
}

pub(super) async fn list_nodes(State(state): State<AppState>) -> Json<Value> {
    let nodes = state.cluster.snapshot();
    let online = nodes
        .iter()
        .filter(|node| node["connection_state"] == "online")
        .count();
    Json(json!({
        "protocol_version": NODE_PROTOCOL_VERSION,
        "heartbeat_timeout_seconds": HEARTBEAT_TIMEOUT_SECONDS,
        "registration_enabled": env::var("HANA_NODE_TOKEN").is_ok_and(|value| !value.trim().is_empty()),
        "dispatch_enabled": false,
        "node_count": nodes.len(),
        "online_count": online,
        "offline_count": nodes.len().saturating_sub(online),
        "nodes": nodes,
    }))
}

pub(super) async fn register_node(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(request): Json<NodeRegistration>,
) -> Result<Json<Value>, ApiError> {
    authorize_node(&headers)?;
    let node = state
        .cluster
        .register(request)
        .map_err(|error| ApiError::new(StatusCode::BAD_REQUEST, error))?;
    Ok(Json(json!({ "registered": true, "node": node })))
}

pub(super) async fn heartbeat(
    State(state): State<AppState>,
    AxumPath(node_id): AxumPath<String>,
    headers: HeaderMap,
    Json(request): Json<NodeHeartbeat>,
) -> Result<Json<Value>, ApiError> {
    authorize_node(&headers)?;
    let node = state
        .cluster
        .heartbeat(&node_id, request)
        .map_err(|error| {
            let status = if error == "Node is not registered" {
                StatusCode::NOT_FOUND
            } else {
                StatusCode::BAD_REQUEST
            };
            ApiError::new(status, error)
        })?;
    Ok(Json(json!({ "accepted": true, "node": node })))
}

pub(super) async fn remove_node(
    State(state): State<AppState>,
    AxumPath(node_id): AxumPath<String>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    // Removing a worker is an administrative action, not an agent action.
    // Do not leave it open when the optional global API-key middleware is off.
    if state.api_key.is_none() {
        return Err(ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "Node removal is disabled: configure HANA_API_KEY for administrator access",
        ));
    }
    state.authorize(&headers)?;
    let removed = state
        .cluster
        .remove(&node_id)
        .map_err(|error| ApiError::new(StatusCode::BAD_REQUEST, error))?;
    Ok(Json(json!({ "removed": removed, "node_id": node_id })))
}

pub(super) async fn schedule_preview(
    State(state): State<AppState>,
    Json(request): Json<SchedulePreviewRequest>,
) -> Result<Json<Value>, ApiError> {
    validate_short_text("workload", &request.workload, 80)
        .map_err(|error| ApiError::new(StatusCode::BAD_REQUEST, error))?;
    if request.required_cpu_cores == 0
        || request.required_cpu_cores > 4096
        || request.required_memory_mb > 1_048_576
    {
        return Err(ApiError::new(
            StatusCode::BAD_REQUEST,
            "Invalid scheduler resource requirements",
        ));
    }
    Ok(Json(state.cluster.preview(request)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn registration(id: &str) -> NodeRegistration {
        NodeRegistration {
            node_id: id.to_string(),
            name: format!("Worker {id}"),
            agent_version: "0.1.0".to_string(),
            protocol_version: NODE_PROTOCOL_VERSION,
            hardware: json!({
                "os": "windows", "arch": "x86_64", "logical_cores": 8,
                "available_memory_mb": 8192, "gpu_backend_supported": false,
                "gpu_devices": []
            }),
            status: "idle".to_string(),
            current_job_id: None,
        }
    }

    #[test]
    fn registry_persists_registration_and_heartbeat() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("nodes.json");
        let registry = NodeRegistry::new(path.clone());
        registry.register(registration("worker-01")).unwrap();
        registry
            .heartbeat(
                "worker-01",
                NodeHeartbeat {
                    status: "running".to_string(),
                    current_job_id: Some("job-7".to_string()),
                    hardware: None,
                },
            )
            .unwrap();
        let reloaded = NodeRegistry::new(path);
        let nodes = reloaded.snapshot();
        assert_eq!(nodes.len(), 1);
        assert_eq!(nodes[0]["status"], "running");
        assert_eq!(nodes[0]["current_job_id"], "job-7");
    }

    #[test]
    fn scheduler_preview_uses_available_resources_and_never_dispatches() {
        let dir = tempdir().unwrap();
        let registry = NodeRegistry::new(dir.path().join("nodes.json"));
        registry.register(registration("worker-01")).unwrap();
        let preview = registry.preview(SchedulePreviewRequest {
            workload: "tabular".to_string(),
            required_cpu_cores: 4,
            required_memory_mb: 4096,
            require_gpu_backend: false,
        });
        assert_eq!(preview["selected_node"]["node_id"], "worker-01");
        assert_eq!(preview["dispatch_enabled"], false);
        let gpu_preview = registry.preview(SchedulePreviewRequest {
            workload: "gpu-model".to_string(),
            required_cpu_cores: 1,
            required_memory_mb: 512,
            require_gpu_backend: true,
        });
        assert!(gpu_preview["selected_node"].is_null());
        assert_eq!(
            gpu_preview["rejected_nodes"][0]["reason"],
            "gpu_backend_unavailable"
        );
    }

    #[test]
    fn registration_rejects_bad_ids_protocol_and_hardware() {
        let dir = tempdir().unwrap();
        let registry = NodeRegistry::new(dir.path().join("nodes.json"));
        assert!(registry.register(registration("../bad")).is_err());
        let mut unsupported = registration("worker-02");
        unsupported.protocol_version = 99;
        assert!(registry.register(unsupported).is_err());
        let mut invalid_hardware = registration("worker-03");
        invalid_hardware.hardware["logical_cores"] = json!(0);
        assert!(registry.register(invalid_hardware).is_err());
    }
}

//! Local pretrained-model runtime adapter.
//!
//! This adapter deliberately talks only to a loopback Ollama server. The
//! native Hana Transformer checkpoints remain isolated and are never treated
//! as pretrained weights for an external model.

use std::time::Duration;

use axum::http::StatusCode;
use axum::Json;
use reqwest::Url;
use serde_json::{json, Value};

use super::ApiError;

const DEFAULT_BASE_URL: &str = "http://127.0.0.1:11434";
const DEFAULT_MODEL: &str = "qwen3:1.7b";

fn base_url() -> Result<Url, ApiError> {
    let raw = std::env::var("HANA_OLLAMA_URL").unwrap_or_else(|_| DEFAULT_BASE_URL.to_string());
    let url = Url::parse(&raw)
        .map_err(|error| ApiError::bad_request(format!("Invalid HANA_OLLAMA_URL: {error}")))?;
    let host = url.host_str().unwrap_or_default();
    let loopback = matches!(host, "localhost" | "127.0.0.1" | "::1");
    if !loopback
        || url.scheme() != "http"
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(ApiError::bad_request(
            "HANA_OLLAMA_URL must be a local http URL on localhost, 127.0.0.1 or ::1 without credentials/query/fragment",
        ));
    }
    Ok(url)
}

fn client() -> Result<reqwest::Client, ApiError> {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(3))
        .timeout(Duration::from_secs(180))
        .build()
        .map_err(ApiError::internal)
}

fn model_name() -> String {
    std::env::var("HANA_OLLAMA_MODEL")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_MODEL.to_string())
}

/// GET /api/language/ollama/status. This reports availability only; it does
/// not download models or silently switch the production backend.
pub async fn status() -> Json<Value> {
    let model = model_name();
    let result = async {
        let base = base_url()?;
        let url = base.join("api/tags").map_err(ApiError::internal)?;
        let response = client()?
            .get(url)
            .send()
            .await
            .map_err(|error| {
                ApiError::new(
                    StatusCode::SERVICE_UNAVAILABLE,
                    format!("Local Ollama is not reachable: {error}"),
                )
            })?;
        if !response.status().is_success() {
            return Err(ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                format!("Ollama returned HTTP {}", response.status()),
            ));
        }
        let body = response.json::<Value>().await.map_err(ApiError::internal)?;
        let installed = body["models"].as_array().cloned().unwrap_or_default();
        let available = installed.iter().any(|item| {
            item["name"].as_str() == Some(model.as_str())
                || item["model"].as_str() == Some(model.as_str())
        });
        Ok::<bool, ApiError>(available)
    }
    .await;

    match result {
        Ok(model_available) => Json(json!({
            "configured": true,
            "online": true,
            "provider": "ollama_local",
            "model": model,
            "model_available": model_available,
            "backend_enabled": std::env::var("HANA_CHAT_BACKEND").is_ok_and(|v| v.eq_ignore_ascii_case("ollama")),
            "privacy": "local_only",
            "message": if model_available { "Local pretrained model is installed and reachable." } else { "Ollama is online, but the configured model has not been pulled yet." }
        })),
        Err(error) => Json(json!({
            "configured": false,
            "online": false,
            "provider": "ollama_local",
            "model": model,
            "model_available": false,
            "backend_enabled": std::env::var("HANA_CHAT_BACKEND").is_ok_and(|v| v.eq_ignore_ascii_case("ollama")),
            "privacy": "local_only",
            "error": error.to_string()
        })),
    }
}

/// Generate one complete answer using the configured local pretrained model.
/// The caller owns conversation persistence and quality validation.
pub async fn generate_reply(messages: &[Value], max_new_tokens: usize, temperature: f64) -> Result<String, ApiError> {
    let base = base_url()?;
    let url = base.join("api/chat").map_err(ApiError::internal)?;
    let model = model_name();
    let response = client()?
        .post(url)
        .json(&json!({
            "model": model,
            "messages": messages,
            "stream": false,
            "think": false,
            "options": {
                "temperature": temperature.clamp(0.1, 1.0),
                "num_predict": max_new_tokens.clamp(1, 512),
                "repeat_penalty": 1.08
            }
        }))
        .send()
        .await
        .map_err(|error| ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            format!("Local pretrained model is not reachable: {error}"),
        ))?;
    if !response.status().is_success() {
        let status = response.status();
        let detail = response.text().await.unwrap_or_default();
        return Err(ApiError::new(
            StatusCode::BAD_GATEWAY,
            format!("Ollama returned HTTP {status}: {}", detail.chars().take(500).collect::<String>()),
        ));
    }
    let body = response.json::<Value>().await.map_err(|error| {
        ApiError::new(StatusCode::BAD_GATEWAY, format!("Invalid Ollama response: {error}"))
    })?;
    let answer = body["message"]["content"].as_str().unwrap_or_default().trim();
    if answer.is_empty() {
        return Err(ApiError::new(
            StatusCode::BAD_GATEWAY,
            "The pretrained model returned an empty answer",
        ));
    }
    Ok(answer.to_string())
}

#[cfg(test)]
mod tests {
    use super::DEFAULT_MODEL;

    #[test]
    fn default_model_is_qwen3_small_instruction_checkpoint() {
        assert_eq!(DEFAULT_MODEL, "qwen3:1.7b");
    }
}

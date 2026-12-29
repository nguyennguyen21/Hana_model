//! Deterministic prompt planning for ComfyUI. This is a local rule-based
//! composer, not an LLM; it preserves the user's intent and makes settings explicit.
use super::{ApiError, AppState};
use axum::{extract::State, Json};
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Debug, Deserialize)]
pub struct PromptRequest {
    pub description: String,
    pub style: Option<String>,
    pub composition: Option<String>,
    pub lighting: Option<String>,
    pub aspect_ratio: Option<String>,
    pub detail_level: Option<String>,
    pub negative_prompt: Option<String>,
}

fn clean(value: Option<&str>, max: usize) -> String {
    value
        .unwrap_or("")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(max)
        .collect()
}

pub async fn compose(
    State(_state): State<AppState>,
    Json(input): Json<PromptRequest>,
) -> Result<Json<Value>, ApiError> {
    let description = clean(Some(&input.description), 1800);
    if description.trim().len() < 3 {
        return Err(ApiError::bad_request(
            "description must contain at least 3 characters",
        ));
    }
    let style = clean(input.style.as_deref(), 160);
    let composition = clean(input.composition.as_deref(), 160);
    let lighting = clean(input.lighting.as_deref(), 160);
    let ratio = clean(input.aspect_ratio.as_deref(), 24);
    let detail = clean(input.detail_level.as_deref(), 80);
    let mut parts = vec![description];
    for (label, value) in [
        ("visual style", style),
        ("composition", composition),
        ("lighting", lighting),
        ("detail", detail),
    ] {
        if !value.is_empty() {
            parts.push(format!("{label}: {value}"));
        }
    }
    if !ratio.is_empty() {
        parts.push(format!("aspect ratio {ratio}"));
    }
    parts.push("coherent subject, clear visual hierarchy, natural anatomy and geometry, consistent perspective, clean edges, high-quality rendering".into());
    let negative = clean(input.negative_prompt.as_deref(), 1200);
    let negative = if negative.is_empty() {
        "low resolution, blurry, distorted anatomy, extra limbs, malformed hands, duplicated subjects, text artifacts, watermark, compression artifacts".to_string()
    } else {
        negative
    };
    Ok(Json(
        json!({"prompt": parts.join(", "), "negative_prompt": negative, "aspect_ratio": if ratio.is_empty() { "1:1" } else { &ratio }, "composer": "hana-rule-based-v1", "mode": "deterministic_prompt_planner", "note": "Bộ soạn prompt theo luật, chưa phải mô hình ngôn ngữ hiểu ngữ nghĩa sâu. Cần workflow ComfyUI có node positive/negative prompt tương ứng."}),
    ))
}

//! Local, provenance-aware lexical retrieval for Hana's knowledge base.
//! The index is built from immutable text sources and uses BM25 only; no
//! external embedding service or pretrained model is involved.

use std::collections::{HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use super::AppState;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

static NEXT_DOCUMENT_ID: AtomicU64 = AtomicU64::new(1);
const MAX_DOCUMENT_BYTES: usize = 5 * 1024 * 1024;
const CHUNK_CHARS: usize = 1000;
const CHUNK_OVERLAP: usize = 120;

type ApiResult = Result<Json<Value>, (StatusCode, Json<Value>)>;

fn fail(status: StatusCode, message: impl Into<String>) -> (StatusCode, Json<Value>) {
    (status, Json(json!({"error": message.into()})))
}

fn root(state: &AppState) -> PathBuf {
    state.root.join("data/language/knowledge")
}

fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 100
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn read_json(path: &std::path::Path) -> Option<Value> {
    serde_json::from_slice(&fs::read(path).ok()?).ok()
}

fn known_open_license(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_uppercase().as_str(),
        "CC0-1.0" | "CC-BY-4.0" | "CC-BY-SA-4.0" | "MIT" | "APACHE-2.0" | "PUBLIC-DOMAIN"
    )
}

fn looks_personal(text: &str) -> bool {
    text.split_whitespace()
        .any(|word| word.contains('@') && word.contains('.'))
        || text.chars().filter(|c| c.is_ascii_digit()).count() >= 9
}

fn tokenize(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|ch: char| !ch.is_alphanumeric())
        .filter(|token| token.chars().count() > 1)
        .map(str::to_owned)
        .collect()
}

fn chunks(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return Vec::new();
    }
    let mut output = Vec::new();
    let mut start = 0usize;
    while start < chars.len() {
        let end = (start + CHUNK_CHARS).min(chars.len());
        let value: String = chars[start..end].iter().collect();
        let value = value.trim().to_owned();
        if !value.is_empty() {
            output.push(value);
        }
        if end == chars.len() {
            break;
        }
        start = end.saturating_sub(CHUNK_OVERLAP);
    }
    output
}

#[derive(Deserialize)]
pub struct UploadRequest {
    title: String,
    publisher: String,
    source_url: String,
    license: String,
    license_url: String,
    content: String,
}

pub async fn upload(
    State(state): State<AppState>,
    Json(request): Json<UploadRequest>,
) -> ApiResult {
    let title = request.title.trim();
    let publisher = request.publisher.trim();
    let source_url = request.source_url.trim();
    let license = request.license.trim();
    let license_url = request.license_url.trim();
    let content = request.content.as_str();
    let normalized_content = content.trim();
    if title.is_empty()
        || title.chars().count() > 240
        || publisher.is_empty()
        || publisher.chars().count() > 160
    {
        return Err(fail(
            StatusCode::BAD_REQUEST,
            "Tiêu đề/đơn vị xuất bản không hợp lệ.",
        ));
    }
    if !(source_url.starts_with("https://") || source_url.starts_with("http://"))
        || !(license_url.starts_with("https://") || license_url.starts_with("http://"))
    {
        return Err(fail(
            StatusCode::BAD_REQUEST,
            "Nguồn và URL giấy phép phải là HTTP(S).",
        ));
    }
    if normalized_content.is_empty() || content.len() > MAX_DOCUMENT_BYTES {
        return Err(fail(
            StatusCode::BAD_REQUEST,
            "Nội dung tài liệu phải từ 1 byte đến 5 MiB.",
        ));
    }
    if !known_open_license(license) {
        return Err(fail(
            StatusCode::UNPROCESSABLE_ENTITY,
            "License chưa nằm trong allowlist; không thể đưa tài liệu vào kho RAG.",
        ));
    }
    let bytes = content.as_bytes();
    let source_hash = sha256(bytes);
    let doc_id = format!(
        "hana-doc-{}-{}",
        hana::data::versioning::unix_timestamp(),
        NEXT_DOCUMENT_ID.fetch_add(1, Ordering::Relaxed)
    );
    let dir = root(&state).join(&doc_id);
    fs::create_dir_all(&dir).map_err(|e| fail(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let mut source = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(dir.join("source.txt"))
        .map_err(|e| fail(StatusCode::CONFLICT, e.to_string()))?;
    source
        .write_all(bytes)
        .and_then(|_| source.sync_all())
        .map_err(|e| fail(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let chunk_rows = chunks(normalized_content);
    let chunk_jsonl = chunk_rows
        .iter()
        .enumerate()
        .map(|(index, text)| {
            serde_json::to_string(&json!({"chunk_index":index,"text":text})).unwrap_or_default()
        })
        .collect::<Vec<_>>()
        .join("\n");
    let chunk_bytes = if chunk_jsonl.is_empty() {
        Vec::new()
    } else {
        format!("{chunk_jsonl}\n").into_bytes()
    };
    let chunks_hash = sha256(&chunk_bytes);
    fs::write(dir.join("chunks.jsonl"), &chunk_bytes)
        .map_err(|e| fail(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let manifest = json!({
        "document_id":doc_id,"title":title,"publisher":publisher,"source_url":source_url,
        "license":license,"license_url":license_url,"source_sha256":source_hash,"chunks_sha256":chunks_hash,
        "source_bytes":bytes.len(),"chunk_count":chunk_rows.len(),"status":"pending_review",
        "reviewer":null,"reviewed_at":null,"review_notes":"",
        "created_at":hana::data::versioning::unix_timestamp()
    });
    fs::write(
        dir.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest).unwrap_or_default(),
    )
    .map_err(|e| fail(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(manifest))
}

pub async fn list(State(state): State<AppState>) -> Json<Value> {
    let mut documents = Vec::new();
    if let Ok(entries) = fs::read_dir(root(&state)) {
        for entry in entries.flatten() {
            if let Some(manifest) = read_json(&entry.path().join("manifest.json")) {
                documents.push(manifest);
            }
        }
    }
    documents.sort_by_key(|doc| std::cmp::Reverse(doc["created_at"].as_u64().unwrap_or(0)));
    Json(json!({"documents":documents,"count":documents.len()}))
}

#[derive(Deserialize)]
pub struct ReviewRequest {
    approved: bool,
    reviewer: String,
    notes: Option<String>,
}

pub async fn review(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Json(request): Json<ReviewRequest>,
) -> ApiResult {
    if !valid_id(&id)
        || request.reviewer.trim().is_empty()
        || request.reviewer.chars().count() > 120
    {
        return Err(fail(
            StatusCode::BAD_REQUEST,
            "Document ID hoặc reviewer không hợp lệ.",
        ));
    }
    let dir = root(&state).join(&id);
    let mut manifest = read_json(&dir.join("manifest.json"))
        .ok_or_else(|| fail(StatusCode::NOT_FOUND, "Không tìm thấy tài liệu."))?;
    let source = fs::read(dir.join("source.txt"))
        .map_err(|e| fail(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    if manifest["source_sha256"].as_str() != Some(sha256(&source).as_str()) {
        return Err(fail(
            StatusCode::CONFLICT,
            "SHA-256 nguồn không khớp manifest.",
        ));
    }
    if request.approved {
        let content = String::from_utf8_lossy(&source);
        if !known_open_license(manifest["license"].as_str().unwrap_or(""))
            || looks_personal(&content)
        {
            return Err(fail(
                StatusCode::UNPROCESSABLE_ENTITY,
                "Tài liệu có license không hợp lệ hoặc dấu hiệu dữ liệu cá nhân.",
            ));
        }
    }
    manifest["status"] = json!(if request.approved {
        "approved"
    } else {
        "rejected"
    });
    manifest["reviewer"] = json!(request.reviewer.trim());
    manifest["reviewed_at"] = json!(hana::data::versioning::unix_timestamp());
    manifest["review_notes"] = json!(request.notes.unwrap_or_default());
    fs::write(
        dir.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest).unwrap_or_default(),
    )
    .map_err(|e| fail(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(manifest))
}

#[derive(Deserialize)]
pub struct SearchRequest {
    query: String,
    top_k: Option<usize>,
}

#[derive(Clone)]
struct SearchChunk {
    citation_id: String,
    document_id: String,
    title: String,
    source_url: String,
    license: String,
    source_sha256: String,
    chunk_index: usize,
    text: String,
    terms: Vec<String>,
}

fn collect_chunks(state: &AppState) -> Vec<SearchChunk> {
    let mut all = Vec::new();
    let Ok(entries) = fs::read_dir(root(state)) else {
        return all;
    };
    for entry in entries.flatten() {
        let dir = entry.path();
        let Some(manifest) = read_json(&dir.join("manifest.json")) else {
            continue;
        };
        if manifest["status"] != "approved" {
            continue;
        }
        let Ok(source) = fs::read(dir.join("source.txt")) else {
            continue;
        };
        let source_hash = sha256(&source);
        if manifest["source_sha256"].as_str() != Some(source_hash.as_str()) {
            continue;
        }
        let Ok(chunk_bytes) = fs::read(dir.join("chunks.jsonl")) else {
            continue;
        };
        if manifest["chunks_sha256"].as_str() != Some(sha256(&chunk_bytes).as_str()) {
            continue;
        }
        let Ok(chunk_file) = String::from_utf8(chunk_bytes) else {
            continue;
        };
        let document_id = manifest["document_id"]
            .as_str()
            .unwrap_or_default()
            .to_owned();
        for line in chunk_file.lines() {
            let Ok(row) = serde_json::from_str::<Value>(line) else {
                continue;
            };
            let Some(text) = row["text"].as_str() else {
                continue;
            };
            let chunk_index = row["chunk_index"].as_u64().unwrap_or(0) as usize;
            all.push(SearchChunk {
                citation_id: format!("{}-C{:04}", document_id, chunk_index + 1),
                document_id: document_id.clone(),
                title: manifest["title"].as_str().unwrap_or("Tài liệu").to_owned(),
                source_url: manifest["source_url"].as_str().unwrap_or("").to_owned(),
                license: manifest["license"].as_str().unwrap_or("").to_owned(),
                source_sha256: source_hash.clone(),
                chunk_index,
                text: text.to_owned(),
                terms: tokenize(text),
            });
        }
    }
    all
}

fn search_chunks(chunks: &[SearchChunk], query: &str, top_k: usize) -> Vec<Value> {
    let query_terms = tokenize(query);
    if query_terms.is_empty() || chunks.is_empty() {
        return Vec::new();
    }
    let n = chunks.len() as f64;
    let avgdl = chunks.iter().map(|chunk| chunk.terms.len()).sum::<usize>() as f64 / n;
    let mut df: HashMap<&str, usize> = HashMap::new();
    for chunk in chunks {
        let unique: HashSet<&str> = chunk.terms.iter().map(String::as_str).collect();
        for term in unique {
            *df.entry(term).or_default() += 1;
        }
    }
    let mut scored = Vec::new();
    for chunk in chunks {
        let mut frequencies: HashMap<&str, usize> = HashMap::new();
        for term in &chunk.terms {
            *frequencies.entry(term.as_str()).or_default() += 1;
        }
        let dl = chunk.terms.len() as f64;
        let mut score = 0.0;
        for term in &query_terms {
            let Some(tf) = frequencies.get(term.as_str()).copied() else {
                continue;
            };
            let doc_freq = *df.get(term.as_str()).unwrap_or(&0) as f64;
            let idf = ((n - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0).ln();
            let k1 = 1.5;
            let b = 0.75;
            score += idf * (tf as f64 * (k1 + 1.0))
                / (tf as f64 + k1 * (1.0 - b + b * dl / avgdl.max(1.0)));
        }
        if score > 0.0 {
            scored.push((score, chunk));
        }
    }
    scored.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.1.citation_id.cmp(&b.1.citation_id))
    });
    scored.into_iter().take(top_k).map(|(score, chunk)| json!({
        "citation_id":chunk.citation_id,"document_id":chunk.document_id,"title":chunk.title,
        "source_url":chunk.source_url,"license":chunk.license,"source_sha256":chunk.source_sha256,
        "chunk_index":chunk.chunk_index,"score":score,"snippet":chunk.text
    })).collect()
}

pub async fn search(
    State(state): State<AppState>,
    Json(request): Json<SearchRequest>,
) -> ApiResult {
    let query = request.query.trim();
    if query.is_empty() || query.chars().count() > 1000 {
        return Err(fail(
            StatusCode::BAD_REQUEST,
            "Truy vấn phải có 1–1000 ký tự.",
        ));
    }
    let top_k = request.top_k.unwrap_or(5).clamp(1, 10);
    let results = search_chunks(&collect_chunks(&state), query, top_k);
    Ok(Json(
        json!({"query":query,"retrieval":"BM25","count":results.len(),"results":results}),
    ))
}

/// Build evidence context for the chat model. Only approved, hash-verified
/// documents are eligible. Citations are returned separately for the UI.
pub(crate) fn retrieve_context(state: &AppState, query: &str) -> (String, Vec<Value>) {
    let results = search_chunks(&collect_chunks(state), query, 1);
    let context = results
        .iter()
        .map(|item| {
            let snippet: String = item["snippet"]
                .as_str()
                .unwrap_or("")
                .chars()
                .take(320)
                .collect();
            format!(
                "[{}] {}\nNguồn: {}\nNội dung: {}",
                item["citation_id"].as_str().unwrap_or("unknown"),
                item["title"].as_str().unwrap_or("Tài liệu"),
                item["source_url"].as_str().unwrap_or(""),
                snippet
            )
        })
        .collect::<Vec<_>>()
        .join("\n\n");
    (context, results)
}

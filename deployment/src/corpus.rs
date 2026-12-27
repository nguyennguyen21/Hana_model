//! Provenance-aware Vietnamese corpus ingestion. Raw JSONL is immutable; all
//! review and quality metadata is stored beside it, never inside the source.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use super::AppState;
use axum::body::Bytes;
use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use axum::Json;
use jsonschema::Draft;
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use unicode_normalization::UnicodeNormalization;

static NEXT_CORPUS_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_EXPORT_ID: AtomicU64 = AtomicU64::new(1);
const MAX_UPLOAD_BYTES: usize = 5 * 1024 * 1024;
const MAX_RECORDS: usize = 20_000;
const CORPUS_SCHEMA: &str = include_str!("../../schemas/vietnamese_corpus_record.schema.json");

type ApiResult = Result<Json<Value>, (StatusCode, Json<Value>)>;

fn fail(status: StatusCode, message: impl Into<String>) -> (StatusCode, Json<Value>) {
    (status, Json(json!({"error": message.into()})))
}

fn corpus_root(state: &AppState) -> PathBuf {
    state.root.join("data/language/corpus")
}

fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 100
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

fn read_json(path: &std::path::Path) -> Option<Value> {
    serde_json::from_slice(&fs::read(path).ok()?).ok()
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn record_text(record: &Value) -> String {
    let mut parts = Vec::new();
    for key in ["instruction", "input", "response", "text"] {
        if let Some(value) = record.get(key).and_then(Value::as_str) {
            parts.push(value.to_owned());
        }
    }
    if let Some(messages) = record.get("messages").and_then(Value::as_array) {
        for message in messages {
            if let Some(content) = message.get("content").and_then(Value::as_str) {
                parts.push(content.to_owned());
            }
        }
    }
    parts.join("\n")
}

fn normalize_record_text(record: &mut Value) {
    for key in ["instruction", "input", "response", "text"] {
        if let Some(value) = record.get(key).and_then(Value::as_str).map(str::to_owned) {
            let normalized: String = value.nfc().collect();
            record[key] = json!(normalized.trim());
        }
    }
    if let Some(messages) = record.get_mut("messages").and_then(Value::as_array_mut) {
        for message in messages {
            if let Some(content) = message
                .get("content")
                .and_then(Value::as_str)
                .map(str::to_owned)
            {
                let normalized: String = content.nfc().collect();
                message["content"] = json!(normalized.trim());
            }
        }
    }
}

fn looks_like_personal_data(text: &str) -> bool {
    if text
        .split_whitespace()
        .any(|word| word.contains('@') && word.contains('.'))
    {
        return true;
    }
    let mut digit_run = 0usize;
    for character in text.chars().chain(std::iter::once(' ')) {
        if character.is_ascii_digit() {
            digit_run += 1;
        } else {
            if (9..=19).contains(&digit_run) {
                return true;
            }
            digit_run = 0;
        }
    }
    for token in text.split_whitespace() {
        let digits = token
            .chars()
            .filter(|character| character.is_ascii_digit())
            .count();
        let separators_only = token.chars().all(|character| {
            character.is_ascii_digit() || matches!(character, '+' | '-' | '.' | '(' | ')' | '/')
        });
        let grouped_numeric_range = token.split_once('-').is_some_and(|(left, right)| {
            let is_grouped_number = |part: &str| {
                let groups: Vec<&str> = part.split(['.', ',']).collect();
                groups.len() >= 2
                    && (1..=3).contains(&groups[0].len())
                    && groups[0].chars().all(|c| c.is_ascii_digit())
                    && groups[1..]
                        .iter()
                        .all(|group| group.len() == 3 && group.chars().all(|c| c.is_ascii_digit()))
            };
            is_grouped_number(left) && is_grouped_number(right)
        });
        if separators_only && (9..=19).contains(&digits) && !grouped_numeric_range {
            return true;
        }
    }
    false
}

fn record_is_exportable(record: &Value) -> bool {
    record["review"]["status"] == "approved"
        && record["source_license_verified"] == true
        && record["privacy_checked"] == true
        && record["review"]["factuality_checked"] == true
        && record["review"]["safety_checked"] == true
        && record["review"]["license_evidence_url"]
            .as_str()
            .is_some_and(|url| is_http_url(url))
        && license_is_known_open(record["source"]["license"].as_str().unwrap_or(""))
        && !looks_like_personal_data(&record_text(record))
}

fn license_is_known_open(license: &str) -> bool {
    matches!(
        license.trim().to_ascii_uppercase().as_str(),
        "CC0-1.0"
            | "CC-BY-3.0"
            | "CC-BY-4.0"
            | "CC-BY-SA-4.0"
            | "MIT"
            | "APACHE-2.0"
            | "PUBLIC-DOMAIN"
    )
}

fn is_http_url(value: &str) -> bool {
    let value = value.trim();
    (value.starts_with("https://") || value.starts_with("http://"))
        && value.split_once("://").is_some_and(|(_, host)| {
            let authority = host.split(['/', '?', '#']).next().unwrap_or("");
            !authority.is_empty()
                && !authority.chars().any(char::is_whitespace)
                && !authority.contains('@')
                && authority.contains('.')
        })
}

fn schema_validator() -> Result<jsonschema::Validator, String> {
    let schema: Value = serde_json::from_str(CORPUS_SCHEMA)
        .map_err(|e| format!("Schema JSON không hợp lệ: {e}"))?;
    jsonschema::options()
        .with_draft(Draft::Draft202012)
        .build(&schema)
        .map_err(|e| format!("Không biên dịch được JSON Schema Draft 2020-12: {e}"))
}

#[derive(Deserialize)]
pub struct UploadQuery {
    filename: Option<String>,
}

pub async fn upload(
    State(state): State<AppState>,
    Query(query): Query<UploadQuery>,
    body: Bytes,
) -> ApiResult {
    if body.is_empty() || body.len() > MAX_UPLOAD_BYTES {
        return Err(fail(
            StatusCode::BAD_REQUEST,
            "JSONL phải có dung lượng từ 1 byte đến 5 MiB",
        ));
    }
    let filename = query
        .filename
        .unwrap_or_else(|| "vietnamese-corpus.jsonl".into());
    if !filename.to_ascii_lowercase().ends_with(".jsonl")
        || filename.contains('/')
        || filename.contains('\\')
    {
        return Err(fail(
            StatusCode::BAD_REQUEST,
            "Chỉ nhận tên tệp .jsonl hợp lệ",
        ));
    }
    let text = std::str::from_utf8(&body)
        .map_err(|_| fail(StatusCode::BAD_REQUEST, "JSONL phải là UTF-8 hợp lệ"))?;
    let validator = schema_validator().map_err(|e| fail(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    let mut records = Vec::new();
    let mut ids = HashSet::new();
    let mut content_hashes = HashSet::new();
    let mut duplicates = 0usize;
    let mut errors = Vec::new();
    let mut domain_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut task_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut privacy_flags = 0usize;
    let mut nfc_warnings = 0usize;
    for (line_index, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        if records.len() >= MAX_RECORDS {
            return Err(fail(
                StatusCode::BAD_REQUEST,
                "Vượt giới hạn 20.000 bản ghi",
            ));
        }
        let mut record: Value = match serde_json::from_str(line) {
            Ok(value) => value,
            Err(error) => {
                errors.push(
                    json!({"line": line_index + 1, "error": format!("JSON không hợp lệ: {error}")}),
                );
                continue;
            }
        };
        let validation_errors: Vec<String> = validator
            .iter_errors(&record)
            .map(|e| format!("{}: {}", e.instance_path, e))
            .collect();
        if !validation_errors.is_empty() {
            errors.push(json!({"line": line_index + 1, "errors": validation_errors}));
            continue;
        }
        if record.get("source_license_verified").is_none() {
            record["source_license_verified"] = json!(false);
        }
        if record.get("privacy_checked").is_none() {
            record["privacy_checked"] = json!(false);
        }
        let id = record["sample_id"].as_str().unwrap_or_default();
        if !ids.insert(id.to_owned()) {
            duplicates += 1;
            errors.push(json!({"line":line_index + 1,"error":"sample_id bị trùng"}));
            continue;
        }
        let content = record_text(&record);
        let normalized: String = content.nfc().collect();
        if normalized != content {
            nfc_warnings += 1;
        }
        normalize_record_text(&mut record);
        let normalized_content = record_text(&record);
        if !content_hashes.insert(sha256(normalized_content.as_bytes())) {
            duplicates += 1;
            errors.push(json!({"line":line_index + 1,"error":"Nội dung trùng sau chuẩn hóa NFC"}));
            continue;
        }
        if looks_like_personal_data(&normalized_content) {
            privacy_flags += 1;
        }
        *domain_counts
            .entry(record["domain"].as_str().unwrap_or("unknown").to_owned())
            .or_default() += 1;
        *task_counts
            .entry(record["task_type"].as_str().unwrap_or("unknown").to_owned())
            .or_default() += 1;
        records.push(record);
    }
    if !errors.is_empty() {
        return Err(fail(StatusCode::UNPROCESSABLE_ENTITY, json!({"message":"Corpus có bản ghi không hợp lệ hoặc trùng; không lưu source.","invalid_count":errors.len(),"duplicate_count":duplicates,"errors":errors.into_iter().take(100).collect::<Vec<_>>() }).to_string()));
    }
    if records.is_empty() {
        return Err(fail(
            StatusCode::BAD_REQUEST,
            "Không có bản ghi hợp lệ trong JSONL",
        ));
    }
    let corpus_id = format!(
        "hana-corpus-{}-{}",
        hana::data::versioning::unix_timestamp(),
        NEXT_CORPUS_ID.fetch_add(1, Ordering::Relaxed)
    );
    let dir = corpus_root(&state).join(&corpus_id);
    fs::create_dir_all(&dir).map_err(|e| fail(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let source_path = dir.join("source.jsonl");
    let mut source = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&source_path)
        .map_err(|e| {
            fail(
                StatusCode::CONFLICT,
                format!("Không thể tạo source bất biến: {e}"),
            )
        })?;
    if let Err(error) = source.write_all(&body).and_then(|_| source.sync_all()) {
        let _ = fs::remove_file(&source_path);
        return Err(fail(StatusCode::INTERNAL_SERVER_ERROR, error.to_string()));
    }
    let source_hash = sha256(&body);
    let unverified_license_count = records
        .iter()
        .filter(|record| record["source_license_verified"] != true)
        .count();
    let metadata = json!({
        "corpus_id": corpus_id, "source_filename": filename, "source_sha256": source_hash,
        "source_bytes": body.len(), "record_count": records.len(), "duplicate_count": duplicates,
        "invalid_count": 0, "domain_counts": domain_counts, "task_counts": task_counts,
        "privacy_flag_count": privacy_flags, "unverified_license_count": unverified_license_count, "nfc_warning_count": nfc_warnings,
        "approved_count": 0, "pending_count": records.len(), "rejected_count": 0,
        "status": "pending_review", "created_at": hana::data::versioning::unix_timestamp(),
        "records": records, "review_events": []
    });
    fs::write(
        dir.join("manifest.json"),
        serde_json::to_vec_pretty(&metadata)
            .map_err(|e| fail(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?,
    )
    .map_err(|e| fail(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let mut response = metadata;
    response.as_object_mut().unwrap().remove("records");
    Ok(Json(response))
}

pub async fn list(State(state): State<AppState>) -> Json<Value> {
    let root = corpus_root(&state);
    let mut corpora = Vec::new();
    if let Ok(entries) = fs::read_dir(&root) {
        for entry in entries.flatten() {
            if let Some(mut metadata) = read_json(&entry.path().join("manifest.json")) {
                if let Some(object) = metadata.as_object_mut() {
                    object.remove("records");
                    object.remove("review_events");
                }
                corpora.push(metadata);
            }
        }
    }
    corpora.sort_by_key(|item| item["created_at"].as_u64().unwrap_or(0));
    Json(json!({"corpora":corpora,"count":corpora.len(),"storage":root.display().to_string()}))
}

pub async fn detail(State(state): State<AppState>, Path(id): Path<String>) -> ApiResult {
    if !valid_id(&id) {
        return Err(fail(StatusCode::BAD_REQUEST, "corpus_id không hợp lệ"));
    }
    let dir = corpus_root(&state).join(&id);
    let manifest = read_json(&dir.join("manifest.json"))
        .ok_or_else(|| fail(StatusCode::NOT_FOUND, "Không tìm thấy corpus"))?;
    let source = fs::read(dir.join("source.jsonl"))
        .map_err(|e| fail(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    if manifest["source_sha256"].as_str() != Some(sha256(&source).as_str()) {
        return Err(fail(
            StatusCode::CONFLICT,
            "SHA-256 source không khớp manifest",
        ));
    }
    Ok(Json(manifest))
}

#[derive(Deserialize)]
pub struct ReviewRequest {
    sample_id: String,
    status: String,
    reviewer: String,
    notes: Option<String>,
    #[serde(default)]
    license_evidence_url: Option<String>,
    #[serde(default)]
    source_license_verified: Option<bool>,
    #[serde(default)]
    privacy_checked: Option<bool>,
    #[serde(default)]
    factuality_checked: Option<bool>,
    #[serde(default)]
    safety_checked: Option<bool>,
}

pub async fn review(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Json(request): Json<ReviewRequest>,
) -> ApiResult {
    if !valid_id(&id) {
        return Err(fail(StatusCode::BAD_REQUEST, "corpus_id không hợp lệ"));
    }
    if !matches!(
        request.status.as_str(),
        "approved" | "rejected" | "needs_revision"
    ) || request.reviewer.trim().is_empty()
    {
        return Err(fail(
            StatusCode::BAD_REQUEST,
            "Trạng thái duyệt hoặc reviewer không hợp lệ",
        ));
    }
    let dir = corpus_root(&state).join(&id);
    let mut manifest = read_json(&dir.join("manifest.json"))
        .ok_or_else(|| fail(StatusCode::NOT_FOUND, "Không tìm thấy corpus"))?;
    let source = fs::read(dir.join("source.jsonl"))
        .map_err(|e| fail(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    if manifest["source_sha256"].as_str() != Some(sha256(&source).as_str()) {
        return Err(fail(
            StatusCode::CONFLICT,
            "SHA-256 source không khớp manifest",
        ));
    }
    let records = manifest["records"]
        .as_array_mut()
        .ok_or_else(|| fail(StatusCode::INTERNAL_SERVER_ERROR, "Manifest thiếu records"))?;
    let record = records
        .iter_mut()
        .find(|r| r["sample_id"].as_str() == Some(request.sample_id.as_str()))
        .ok_or_else(|| fail(StatusCode::NOT_FOUND, "Không tìm thấy sample_id"))?;
    if let Some(verified) = request.source_license_verified {
        record["source_license_verified"] = json!(verified);
    }
    if let Some(evidence_url) = request.license_evidence_url.as_deref() {
        if !is_http_url(evidence_url) {
            return Err(fail(
                StatusCode::BAD_REQUEST,
                "URL bằng chứng giấy phép phải là địa chỉ HTTP(S) hợp lệ.",
            ));
        }
        record["review"]["license_evidence_url"] = json!(evidence_url.trim());
    }
    if record["source_license_verified"] == true
        && !record["review"]["license_evidence_url"]
            .as_str()
            .is_some_and(is_http_url)
    {
        return Err(fail(
            StatusCode::UNPROCESSABLE_ENTITY,
            "Không thể đánh dấu license đã xác minh nếu chưa lưu URL bằng chứng theo từng tài liệu.",
        ));
    }
    if let Some(checked) = request.privacy_checked {
        record["privacy_checked"] = json!(checked);
    }
    if let Some(checked) = request.factuality_checked {
        record["review"]["factuality_checked"] = json!(checked);
    }
    if let Some(checked) = request.safety_checked {
        record["review"]["safety_checked"] = json!(checked);
    }
    if request.status == "approved" {
        if record["source_license_verified"] != true
            || !record["review"]["license_evidence_url"]
                .as_str()
                .is_some_and(is_http_url)
            || record["privacy_checked"] != true
            || record["review"]["factuality_checked"] != true
            || record["review"]["safety_checked"] != true
        {
            return Err(fail(
                StatusCode::UNPROCESSABLE_ENTITY,
                "Không thể duyệt: cần xác nhận license, lưu URL bằng chứng giấy phép theo từng tài liệu, kiểm tra quyền riêng tư, độ chính xác và an toàn.",
            ));
        }
        if !license_is_known_open(record["source"]["license"].as_str().unwrap_or("")) {
            return Err(fail(
                StatusCode::UNPROCESSABLE_ENTITY,
                "License chưa nằm trong allowlist; cần xác minh quyền sử dụng trước khi duyệt.",
            ));
        }
        if looks_like_personal_data(&record_text(record)) {
            return Err(fail(
                StatusCode::UNPROCESSABLE_ENTITY,
                "Phát hiện dấu hiệu dữ liệu cá nhân; cần xử lý trước khi duyệt.",
            ));
        }
    }
    record["review"]["status"] = json!(request.status);
    record["review"]["reviewer"] = json!(request.reviewer);
    record["review"]["reviewed_at"] = json!(rfc3339_now());
    record["review"]["notes"] = json!(request.notes.unwrap_or_default());
    let event = json!({
        "sample_id": record["sample_id"],
        "status": record["review"]["status"],
        "reviewer": record["review"]["reviewer"],
        "reviewed_at": record["review"]["reviewed_at"],
        "notes": record["review"]["notes"],
        "license_evidence_url": record["review"]["license_evidence_url"],
        "source_license_verified": record["source_license_verified"],
        "privacy_checked": record["privacy_checked"],
        "factuality_checked": record["review"]["factuality_checked"],
        "safety_checked": record["review"]["safety_checked"],
        "at": hana::data::versioning::unix_timestamp()
    });
    let mut approved = 0usize;
    let mut rejected = 0usize;
    let mut pending = 0usize;
    for item in records.iter() {
        match item["review"]["status"].as_str().unwrap_or("pending") {
            "approved" => approved += 1,
            "rejected" => rejected += 1,
            _ => pending += 1,
        }
    }
    let total_records = records.len();
    manifest["review_events"]
        .as_array_mut()
        .map(|events| events.push(event));
    manifest["approved_count"] = json!(approved);
    manifest["rejected_count"] = json!(rejected);
    manifest["pending_count"] = json!(pending);
    manifest["status"] = json!(if pending == 0 && rejected == 0 {
        "approved"
    } else if approved == 0 && rejected == total_records {
        "rejected"
    } else {
        "pending_review"
    });
    fs::write(
        dir.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)
            .map_err(|e| fail(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?,
    )
    .map_err(|e| fail(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(
        json!({"corpus_id":id,"sample_id":request.sample_id,"status":request.status,"approved_count":approved,"pending_count":pending,"rejected_count":rejected}),
    ))
}

pub async fn quality(State(state): State<AppState>, Path(id): Path<String>) -> ApiResult {
    if !valid_id(&id) {
        return Err(fail(StatusCode::BAD_REQUEST, "corpus_id không hợp lệ"));
    }
    let manifest = read_json(&corpus_root(&state).join(&id).join("manifest.json"))
        .ok_or_else(|| fail(StatusCode::NOT_FOUND, "Không tìm thấy corpus"))?;
    let records = manifest["records"]
        .as_array()
        .ok_or_else(|| fail(StatusCode::INTERNAL_SERVER_ERROR, "Manifest thiếu records"))?;
    let mut review_status_counts = BTreeMap::from([
        ("pending".to_owned(), 0usize),
        ("approved".to_owned(), 0usize),
        ("needs_revision".to_owned(), 0usize),
        ("rejected".to_owned(), 0usize),
    ]);
    let mut source_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut license_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut domain_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut task_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut split_groups: BTreeMap<String, String> = BTreeMap::new();
    let mut split_group_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut split_group_assignment_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut pii_heuristic_flags = 0usize;
    let mut license_verified_count = 0usize;
    let mut evidence_missing_count = 0usize;
    let mut privacy_checked_count = 0usize;
    let mut factuality_checked_count = 0usize;
    let mut safety_checked_count = 0usize;
    let mut exportable_count = 0usize;
    let mut split_leakage_groups = HashSet::new();
    for record in records {
        let status = record["review"]["status"].as_str().unwrap_or("pending");
        *review_status_counts.entry(status.to_owned()).or_default() += 1;
        *source_counts
            .entry(
                record["source"]["publisher"]
                    .as_str()
                    .unwrap_or("unknown")
                    .to_owned(),
            )
            .or_default() += 1;
        *license_counts
            .entry(
                record["source"]["license"]
                    .as_str()
                    .unwrap_or("unknown")
                    .to_owned(),
            )
            .or_default() += 1;
        *domain_counts
            .entry(record["domain"].as_str().unwrap_or("unknown").to_owned())
            .or_default() += 1;
        *task_counts
            .entry(record["task_type"].as_str().unwrap_or("unknown").to_owned())
            .or_default() += 1;
        if looks_like_personal_data(&record_text(record)) {
            pii_heuristic_flags += 1;
        }
        if record["source_license_verified"] == true {
            license_verified_count += 1;
        }
        if !record["review"]["license_evidence_url"]
            .as_str()
            .is_some_and(is_http_url)
        {
            evidence_missing_count += 1;
        }
        if record["privacy_checked"] == true {
            privacy_checked_count += 1;
        }
        if record["review"]["factuality_checked"] == true {
            factuality_checked_count += 1;
        }
        if record["review"]["safety_checked"] == true {
            safety_checked_count += 1;
        }
        if record_is_exportable(record) {
            exportable_count += 1;
        }
        if status == "approved" && record_is_exportable(record) {
            let sample_id = record["sample_id"].as_str().unwrap_or("unknown");
            let group = record["split_group"]
                .as_str()
                .filter(|v| !v.trim().is_empty())
                .unwrap_or(sample_id);
            let split = split_for_group(group, 42).to_owned();
            *split_group_counts.entry(split.clone()).or_default() += 1;
            if let Some(previous) = split_groups.insert(group.to_owned(), split.clone()) {
                if previous != split {
                    split_leakage_groups.insert(group.to_owned());
                }
            } else {
                *split_group_assignment_counts.entry(split).or_default() += 1;
            }
        }
    }
    let distinct_split_groups = records
        .iter()
        .filter(|record| record["review"]["status"] == "approved" && record_is_exportable(record))
        .map(|record| {
            record["split_group"]
                .as_str()
                .filter(|v| !v.trim().is_empty())
                .unwrap_or_else(|| record["sample_id"].as_str().unwrap_or("unknown"))
        })
        .collect::<HashSet<_>>()
        .len();
    let leakage_count = split_leakage_groups.len();
    let missing_splits = ["train", "validation", "test"]
        .into_iter()
        .filter(|split| {
            split_group_assignment_counts
                .get(*split)
                .copied()
                .unwrap_or(0)
                == 0
        })
        .collect::<Vec<_>>();
    let blocking_reasons = [
        (
            exportable_count == 0,
            "No approved records meet export checks",
        ),
        (
            distinct_split_groups < 3,
            "Fewer than three approved split groups",
        ),
        (
            !missing_splits.is_empty(),
            "At least one of train/validation/test has no assigned group",
        ),
        (leakage_count > 0, "Split-group leakage detected"),
        (
            pii_heuristic_flags > 0,
            "PII heuristic flags require manual review",
        ),
    ]
    .into_iter()
    .filter_map(|(blocked, reason)| blocked.then_some(reason))
    .collect::<Vec<_>>();
    let split_ready = exportable_count > 0
        && distinct_split_groups >= 3
        && missing_splits.is_empty()
        && leakage_count == 0;
    Ok(Json(json!({
        "corpus_id": id, "record_count": records.len(), "domain_counts": domain_counts,
        "task_counts": task_counts, "source_counts": source_counts, "license_counts": license_counts,
        "review_status_counts": review_status_counts, "license_verified_count": license_verified_count,
        "license_unverified_count": records.len().saturating_sub(license_verified_count),
        "license_evidence_missing_count": evidence_missing_count, "privacy_checked_count": privacy_checked_count,
        "factuality_checked_count": factuality_checked_count, "safety_checked_count": safety_checked_count,
        "duplicate_count": manifest["duplicate_count"], "pii_heuristic_flag_count": pii_heuristic_flags,
        "duplicate_check_note": "Exact sample_id and NFC-normalized content duplicates are rejected during ingestion; this does not detect semantic or near-duplicate text.",
        "pii_heuristic_note": "Regex heuristic only; zero flags do not prove absence of personal data.",
        "nfc_warning_count": manifest["nfc_warning_count"], "approved_count": manifest["approved_count"],
        "pending_count": manifest["pending_count"], "rejected_count": manifest["rejected_count"],
        "status": manifest["status"], "source_sha256": manifest["source_sha256"],
        "split": {"seed": 42, "policy": "deterministic 80/10/10 by split_group; fallback to sample_id",
            "approved_exportable_records": exportable_count, "distinct_groups": distinct_split_groups,
            "record_counts": split_group_counts, "group_counts": split_group_assignment_counts,
            "missing_splits": missing_splits, "leakage_group_count": leakage_count,
            "leakage_groups": split_leakage_groups, "ready": split_ready},
        "export_readiness": {"eligible_record_count": exportable_count, "ready": blocking_reasons.is_empty(), "blocking_reasons": blocking_reasons}
    })))
}

fn extractive_opening(text: &str) -> String {
    let mut end = 0usize;
    let mut sentence_count = 0usize;
    for (index, character) in text.char_indices() {
        if ".!?。！？".contains(character) {
            end = index + character.len_utf8();
            sentence_count += 1;
            if sentence_count >= 2 {
                break;
            }
        }
    }
    if end == 0 {
        text.chars()
            .take(600)
            .collect::<String>()
            .trim()
            .to_string()
    } else {
        text[..end].trim().to_string()
    }
}

/// Create a separate, review-pending SFT candidate corpus from approved text
/// documents. Responses are extractive opening sentences, not model-generated
/// claims; every candidate retains the original source and split_group.
pub async fn derive_sft_candidates(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> ApiResult {
    if !valid_id(&id) {
        return Err(fail(StatusCode::BAD_REQUEST, "corpus_id không hợp lệ"));
    }
    let parent_dir = corpus_root(&state).join(&id);
    let parent_manifest = read_json(&parent_dir.join("manifest.json"))
        .ok_or_else(|| fail(StatusCode::NOT_FOUND, "Không tìm thấy corpus"))?;
    let parent_source = fs::read(parent_dir.join("source.jsonl"))
        .map_err(|error| fail(StatusCode::INTERNAL_SERVER_ERROR, error.to_string()))?;
    let parent_hash = sha256(&parent_source);
    if parent_manifest["source_sha256"].as_str() != Some(parent_hash.as_str()) {
        return Err(fail(
            StatusCode::CONFLICT,
            "SHA-256 source corpus không khớp manifest",
        ));
    }
    let parent_records = parent_manifest["records"]
        .as_array()
        .ok_or_else(|| fail(StatusCode::INTERNAL_SERVER_ERROR, "Manifest thiếu records"))?;
    let mut candidates = Vec::new();
    let mut seen = HashSet::new();
    for record in parent_records {
        if record["review"]["status"] != "approved"
            || record["source_license_verified"] != true
            || record["privacy_checked"] != true
            || record["review"]["factuality_checked"] != true
            || record["review"]["safety_checked"] != true
        {
            continue;
        }
        let Some(text) = record["text"].as_str() else {
            continue;
        };
        if text.chars().count() < 100 || text.len() > 64 * 1024 {
            continue;
        }
        let answer = extractive_opening(text);
        if answer.chars().count() < 40 {
            continue;
        }
        let source_id = record["sample_id"].as_str().unwrap_or("source");
        let candidate_id = format!("sft-{}", &sha256(source_id.as_bytes())[..20]);
        if !seen.insert(candidate_id.clone()) {
            continue;
        }
        let title = record["source"]["title"]
            .as_str()
            .unwrap_or("tài liệu nguồn");
        let mut tags = record["tags"].as_array().cloned().unwrap_or_default();
        if !tags
            .iter()
            .any(|tag| tag.as_str() == Some("extractive-sft-candidate"))
        {
            tags.push(json!("extractive-sft-candidate"));
        }
        candidates.push(json!({
            "sample_id": candidate_id,
            "language": "vi",
            "domain": record["domain"],
            "task_type": "contextual_qa",
            "difficulty": record["difficulty"].as_str().unwrap_or("intermediate"),
            "tags": tags,
            "source": record["source"],
            "review": {
                "status": "pending",
                "reviewer": "extractive-candidate-generator-v1",
                "reviewed_at": null,
                "notes": format!("Candidate được tạo bằng cách trích xuất phần mở đầu từ tài liệu {source_id}. Cần người duyệt kiểm tra câu hỏi, câu trả lời, ngữ cảnh, license và an toàn trước khi SFT."),
                "factuality_checked": false,
                "safety_checked": false
            },
            "privacy_checked": false,
            "source_license_verified": false,
            "split_group": record["split_group"],
            "instruction": format!("Dựa trên tài liệu nguồn '{title}', hãy nêu phần giới thiệu mô tả chủ đề chính. Chỉ sử dụng thông tin trong ngữ cảnh, không thêm dữ kiện ngoài tài liệu."),
            "input": text,
            "response": answer
        }));
    }
    if candidates.is_empty() {
        return Err(fail(
            StatusCode::CONFLICT,
            "Không có text_document_record đã duyệt đầy đủ license, privacy, factuality và safety để tạo SFT candidate.",
        ));
    }
    let content = candidates
        .iter()
        .map(serde_json::to_string)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| fail(StatusCode::INTERNAL_SERVER_ERROR, error.to_string()))?
        .join("\n");
    let source_bytes = format!("{content}\n").into_bytes();
    let corpus_id = format!(
        "hana-corpus-sft-{}-{}",
        hana::data::versioning::unix_timestamp(),
        NEXT_CORPUS_ID.fetch_add(1, Ordering::Relaxed)
    );
    let dir = corpus_root(&state).join(&corpus_id);
    fs::create_dir_all(&dir)
        .map_err(|error| fail(StatusCode::INTERNAL_SERVER_ERROR, error.to_string()))?;
    let mut source = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(dir.join("source.jsonl"))
        .map_err(|error| fail(StatusCode::CONFLICT, error.to_string()))?;
    source
        .write_all(&source_bytes)
        .and_then(|_| source.sync_all())
        .map_err(|error| fail(StatusCode::INTERNAL_SERVER_ERROR, error.to_string()))?;
    let mut domain_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut task_counts: BTreeMap<String, usize> = BTreeMap::new();
    for candidate in &candidates {
        *domain_counts
            .entry(candidate["domain"].as_str().unwrap_or("other").to_string())
            .or_default() += 1;
        *task_counts.entry("contextual_qa".to_string()).or_default() += 1;
    }
    let source_hash = sha256(&source_bytes);
    let manifest = json!({
        "corpus_id": corpus_id,
        "source_filename": format!("derived-sft-from-{id}.jsonl"),
        "source_sha256": source_hash,
        "source_bytes": source_bytes.len(),
        "record_count": candidates.len(),
        "duplicate_count": 0,
        "invalid_count": 0,
        "domain_counts": domain_counts,
        "task_counts": task_counts,
        "privacy_flag_count": 0,
        "unverified_license_count": candidates.len(),
        "nfc_warning_count": 0,
        "approved_count": 0,
        "pending_count": candidates.len(),
        "rejected_count": 0,
        "status": "pending_review",
        "created_at": hana::data::versioning::unix_timestamp(),
        "parent_corpus_id": id,
        "parent_source_sha256": parent_hash,
        "derivation": {
            "method": "extractive_opening_sentences_v1",
            "model_generated": false,
            "requires_manual_review": true,
            "split_group_policy": "copied_from_parent_source"
        },
        "records": candidates,
        "review_events": []
    });
    fs::write(
        dir.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)
            .map_err(|error| fail(StatusCode::INTERNAL_SERVER_ERROR, error.to_string()))?,
    )
    .map_err(|error| fail(StatusCode::INTERNAL_SERVER_ERROR, error.to_string()))?;
    Ok(Json(json!({
        "corpus_id": corpus_id,
        "parent_corpus_id": id,
        "record_count": candidates.len(),
        "approved_count": 0,
        "pending_count": candidates.len(),
        "unverified_license_count": candidates.len(),
        "status": "pending_review",
        "derivation": manifest["derivation"],
        "source_sha256": source_hash
    })))
}

fn rfc3339_now() -> String {
    let seconds = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64;
    let days = seconds.div_euclid(86_400);
    let day_seconds = seconds.rem_euclid(86_400);
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let mut year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = mp + if mp < 10 { 3 } else { -9 };
    year += i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        day_seconds / 3600,
        (day_seconds % 3600) / 60,
        day_seconds % 60
    )
}

fn split_for_group(group: &str, seed: u64) -> &'static str {
    let digest = sha256(format!("{seed}:{group}").as_bytes());
    let bucket = u32::from_str_radix(&digest[..8], 16).unwrap_or(0) % 100;
    if bucket < 80 {
        "train"
    } else if bucket < 90 {
        "validation"
    } else {
        "test"
    }
}

#[derive(Deserialize, Default)]
pub struct ExportRequest {
    seed: Option<u64>,
}

pub async fn export_sft(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Json(request): Json<ExportRequest>,
) -> ApiResult {
    if !valid_id(&id) {
        return Err(fail(StatusCode::BAD_REQUEST, "corpus_id không hợp lệ"));
    }
    let dir = corpus_root(&state).join(&id);
    let manifest = read_json(&dir.join("manifest.json"))
        .ok_or_else(|| fail(StatusCode::NOT_FOUND, "Không tìm thấy corpus"))?;
    let source = fs::read(dir.join("source.jsonl"))
        .map_err(|e| fail(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let source_hash = sha256(&source);
    if manifest["source_sha256"].as_str() != Some(source_hash.as_str()) {
        return Err(fail(
            StatusCode::CONFLICT,
            "SHA-256 source không khớp manifest",
        ));
    }
    let seed = request.seed.unwrap_or(42);
    let records = manifest["records"]
        .as_array()
        .ok_or_else(|| fail(StatusCode::INTERNAL_SERVER_ERROR, "Manifest thiếu records"))?;
    let mut output: BTreeMap<&str, Vec<Value>> = BTreeMap::from([
        ("train", Vec::new()),
        ("validation", Vec::new()),
        ("test", Vec::new()),
    ]);
    let mut pretraining: BTreeMap<&str, Vec<Value>> = BTreeMap::from([
        ("train", Vec::new()),
        ("validation", Vec::new()),
        ("test", Vec::new()),
    ]);
    let mut sidecar = Vec::new();
    let mut pretraining_sidecar = Vec::new();
    let mut skipped = 0usize;
    for record in records {
        if record["review"]["status"] != "approved" {
            skipped += 1;
            continue;
        }
        if !record_is_exportable(record) {
            return Err(fail(
                StatusCode::UNPROCESSABLE_ENTITY,
                format!(
                    "Bản ghi {} thiếu xác minh license, privacy, factuality hoặc safety; không thể export",
                    record["sample_id"]
                ),
            ));
        }
        let sample_id = record["sample_id"].as_str().unwrap_or("unknown");
        let group = record["split_group"]
            .as_str()
            .filter(|v| !v.trim().is_empty())
            .unwrap_or(sample_id);
        let split = split_for_group(group, seed);
        if let Some(text) = record["text"].as_str() {
            let rows = pretraining.get_mut(split).expect("known split");
            let row_index = rows.len();
            rows.push(json!({"text": text}));
            pretraining_sidecar.push(json!({
                "split":split,"row_index":row_index,"sample_id":sample_id,
                "split_group":group,"source_sha256":source_hash,
                "source":record["source"],"review":record["review"],
                "source_license_verified":record["source_license_verified"],
                "privacy_checked":record["privacy_checked"],
                "domain":record["domain"],"task_type":record["task_type"],
                "license":record["source"]["license"]
            }));
            continue;
        }
        let mut examples = Vec::new();
        if let Some(instruction) = record["instruction"].as_str() {
            examples.push((0usize, json!({"instruction":instruction,"input":record["input"].as_str().unwrap_or(""),"response":record["response"].as_str().unwrap_or("")})));
        } else if let Some(messages) = record["messages"].as_array() {
            let mut context = Vec::new();
            for (turn, message) in messages.iter().enumerate() {
                let role = message["role"].as_str().unwrap_or("");
                let content = message["content"].as_str().unwrap_or("");
                if role == "assistant" {
                    if !context.is_empty() {
                        examples.push((turn, json!({"instruction":"Hãy trả lời lượt tiếp theo của cuộc hội thoại bằng tiếng Việt.","input":context.join("\n"),"response":content})));
                    }
                    context.push(format!("Trợ lý: {content}"));
                } else if role == "user" {
                    context.push(format!("Người dùng: {content}"));
                }
            }
        }
        for (turn_index, example) in examples {
            let output_rows = output.get_mut(split).expect("known split");
            let row_index = output_rows.len();
            output_rows.push(example);
            sidecar.push(json!({"split":split,"row_index":row_index,"sample_id":sample_id,"turn_index":turn_index,"split_group":group,"source_sha256":source_hash,"source":record["source"],"review":record["review"],"source_license_verified":record["source_license_verified"],"privacy_checked":record["privacy_checked"],"domain":record["domain"],"task_type":record["task_type"],"license":record["source"]["license"],"reviewer":record["review"]["reviewer"]}));
        }
    }
    let total: usize = output.values().map(Vec::len).sum();
    let pretraining_total: usize = pretraining.values().map(Vec::len).sum();
    if total + pretraining_total == 0 {
        return Err(fail(
            StatusCode::CONFLICT,
            "Chưa có bản ghi approved đủ điều kiện export; không tạo tệp huấn luyện.",
        ));
    }
    let export_id = format!(
        "{}-{}-{}",
        &source_hash[..12],
        hana::data::versioning::unix_timestamp(),
        NEXT_EXPORT_ID.fetch_add(1, Ordering::Relaxed)
    );
    let export_dir = corpus_root(&state).join("exports").join(&export_id);
    fs::create_dir_all(&export_dir)
        .map_err(|e| fail(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let mut split_counts = BTreeMap::new();
    for (name, rows) in &output {
        let bytes = rows
            .iter()
            .map(serde_json::to_string)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| fail(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
            .join("\n");
        let content = if bytes.is_empty() {
            Vec::new()
        } else {
            format!("{bytes}\n").into_bytes()
        };
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(export_dir.join(format!("{name}.jsonl")))
            .map_err(|e| fail(StatusCode::CONFLICT, e.to_string()))?;
        file.write_all(&content)
            .and_then(|_| file.sync_all())
            .map_err(|e| fail(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        split_counts.insert(*name, rows.len());
    }
    let mut pretraining_counts = BTreeMap::new();
    for (name, rows) in &pretraining {
        let bytes = rows
            .iter()
            .map(serde_json::to_string)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| fail(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
            .join("\n");
        let content = if bytes.is_empty() {
            Vec::new()
        } else {
            format!("{bytes}\n").into_bytes()
        };
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(export_dir.join(format!("pretrain_{name}.jsonl")))
            .map_err(|e| fail(StatusCode::CONFLICT, e.to_string()))?;
        file.write_all(&content)
            .and_then(|_| file.sync_all())
            .map_err(|e| fail(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        pretraining_counts.insert(*name, rows.len());
    }
    let sidecar_content = sidecar
        .iter()
        .map(serde_json::to_string)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| fail(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .join("\n");
    fs::write(
        export_dir.join("sidecar.jsonl"),
        if sidecar_content.is_empty() {
            Vec::new()
        } else {
            format!("{sidecar_content}\n").into_bytes()
        },
    )
    .map_err(|e| fail(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let pretraining_sidecar_content = pretraining_sidecar
        .iter()
        .map(serde_json::to_string)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| fail(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .join("\n");
    fs::write(
        export_dir.join("pretrain_sidecar.jsonl"),
        if pretraining_sidecar_content.is_empty() {
            Vec::new()
        } else {
            format!("{pretraining_sidecar_content}\n").into_bytes()
        },
    )
    .map_err(|e| fail(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let mut files_sha256 = BTreeMap::new();
    for filename in [
        "train.jsonl",
        "validation.jsonl",
        "test.jsonl",
        "sidecar.jsonl",
        "pretrain_train.jsonl",
        "pretrain_validation.jsonl",
        "pretrain_test.jsonl",
        "pretrain_sidecar.jsonl",
    ] {
        let bytes = fs::read(export_dir.join(filename))
            .map_err(|e| fail(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        files_sha256.insert(filename, sha256(&bytes));
    }
    let export_manifest = json!({"export_id":export_id,"corpus_id":id,"source_sha256":source_hash,"seed":seed,"split_strategy":"stable hash of split_group; 80/10/10 buckets","counts":split_counts,"total_examples":total,"pretraining_counts":pretraining_counts,"pretraining_total_documents":pretraining_total,"skipped_not_approved":skipped,"format":{"instruction":"string","input":"string","response":"string"},"pretraining_format":{"text":"string"},"sidecar":"sidecar.jsonl","pretraining_sidecar":"pretrain_sidecar.jsonl","files_sha256":files_sha256,"created_at":hana::data::versioning::unix_timestamp()});
    fs::write(
        export_dir.join("manifest.json"),
        serde_json::to_vec_pretty(&export_manifest)
            .map_err(|e| fail(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?,
    )
    .map_err(|e| fail(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(
        json!({"export":export_manifest,"path":export_dir.display().to_string()}),
    ))
}

#[cfg(test)]
mod tests {
    use super::{
        looks_like_personal_data, normalize_record_text, record_is_exportable, schema_validator,
    };
    use serde_json::json;

    #[test]
    fn personal_data_heuristic_detects_identifiers_without_counting_all_years() {
        assert!(looks_like_personal_data(
            "Liên hệ số điện thoại 0912345678 để biết thêm."
        ));
        assert!(looks_like_personal_data(
            "Email liên hệ: person@example.org"
        ));
        assert!(looks_like_personal_data("Số định danh 079123456789."));
        assert!(!looks_like_personal_data(
            "Các mốc lịch sử gồm năm 1945, 1975, 1986, 2000 và 2024 trong tài liệu."
        ));
        assert!(!looks_like_personal_data(
            "Sản lượng dao động trong khoảng 50.000-60.000 đơn vị mỗi năm."
        ));
    }

    #[test]
    fn corpus_schema_accepts_all_twelve_project_domains_for_pretraining_text() {
        let validator = schema_validator().unwrap();
        let domains = [
            "education",
            "technology",
            "science_engineering",
            "mathematics",
            "business",
            "law_society",
            "health",
            "communication_creativity",
            "general",
            "entertainment",
            "news",
            "other",
        ];
        for (index, domain) in domains.iter().enumerate() {
            let record = json!({
                "sample_id": format!("domain-test-{index}"),
                "language": "vi",
                "domain": domain,
                "task_type": "pretraining_text",
                "source": {
                    "title": "Test source",
                    "publisher": "Test publisher",
                    "url": "https://example.org/source",
                    "license": "CC-BY-4.0",
                    "license_url": "https://creativecommons.org/licenses/by/4.0/",
                    "accessed_at": "2026-12-27",
                    "revision_id": "rev-123",
                    "revision_timestamp": "2026-12-27T08:00:00Z",
                    "content_sha256": "a".repeat(64)
                },
                "review": {"status":"pending","reviewer":"pending","reviewed_at":null},
                "privacy_checked": false,
                "source_license_verified": false,
                "split_group": format!("group-{index}"),
                "text": "Một tài liệu tiếng Việt dùng để kiểm tra schema của corpus và xác nhận miền kiến thức được chấp nhận. Nội dung này dài hơn một trăm ký tự để thỏa điều kiện bản ghi văn bản thô."
            });
            assert!(
                validator.is_valid(&record),
                "domain {domain} should be accepted"
            );
        }
    }

    #[test]
    fn normalization_applies_nfc_to_text_and_message_content() {
        let mut record = json!({
            "text": "ho\u{0302}c",
            "messages": [{"role":"user","content":"tie\u{0302}\u{0301}ng Vie\u{0323}\u{0302}t"}]
        });
        normalize_record_text(&mut record);
        assert_eq!(record["text"], "hôc");
        assert_eq!(record["messages"][0]["content"], "tiếng Việt");
    }

    #[test]
    fn export_requires_all_human_review_and_license_privacy_gates() {
        let mut record = json!({
            "sample_id": "approved-record-001",
            "review": {
                "status": "approved",
                "factuality_checked": true,
                "safety_checked": true,
                "license_evidence_url": "https://example.org/license"
            },
            "source": {"license": "CC-BY-SA-4.0"},
            "source_license_verified": true,
            "privacy_checked": true,
            "text": "Tài liệu này mô tả một chủ đề kiến thức bằng tiếng Việt và có đủ độ dài để dùng trong kiểm tra điều kiện export an toàn."
        });
        assert!(record_is_exportable(&record));

        record["review"]
            .as_object_mut()
            .unwrap()
            .remove("license_evidence_url");
        assert!(!record_is_exportable(&record));
        record["review"]["license_evidence_url"] = json!("https://example.org/license");

        record["source_license_verified"] = json!(false);
        assert!(!record_is_exportable(&record));
        record["source_license_verified"] = json!(true);

        record["privacy_checked"] = json!(false);
        assert!(!record_is_exportable(&record));
        record["privacy_checked"] = json!(true);

        record["review"]["factuality_checked"] = json!(false);
        assert!(!record_is_exportable(&record));
        record["review"]["factuality_checked"] = json!(true);

        record["review"]["safety_checked"] = json!(false);
        assert!(!record_is_exportable(&record));
    }
}

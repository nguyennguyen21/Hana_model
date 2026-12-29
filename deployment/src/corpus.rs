//! Provenance-aware Vietnamese corpus ingestion. Raw JSONL is immutable; all
//! review and quality metadata is stored beside it, never inside the source.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use super::AppState;
use axum::body::Bytes;
use axum::extract::{Extension, Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::Json;
use jsonschema::Draft;
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use unicode_normalization::UnicodeNormalization;

static NEXT_CORPUS_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_EXPORT_ID: AtomicU64 = AtomicU64::new(1);
static REVIEW_WRITE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
const AUDIT_GENESIS: &str = "0000000000000000000000000000000000000000000000000000000000000000";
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

/// Hash-chain validation for the append-only reviewer decision journal.
/// The manifest stores the last committed hash so a truncated or edited log
/// fails closed instead of silently accepting a rewritten review history.
fn read_review_audit(path: &std::path::Path) -> Result<(u64, String), String> {
    if !path.exists() {
        return Ok((0, AUDIT_GENESIS.to_owned()));
    }
    let bytes = fs::read(path).map_err(|error| format!("cannot read audit journal: {error}"))?;
    let mut sequence = 0u64;
    let mut previous_hash = AUDIT_GENESIS.to_owned();
    for (line_index, line) in bytes
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .enumerate()
    {
        let mut event: Value = serde_json::from_slice(line).map_err(|_| {
            format!(
                "audit journal contains invalid JSON at line {}",
                line_index + 1
            )
        })?;
        let stored_hash = event["event_hash"].as_str().unwrap_or_default().to_owned();
        let expected_previous = event["previous_hash"].as_str().unwrap_or_default();
        let expected_sequence = event["sequence"].as_u64().unwrap_or(0);
        if expected_sequence != sequence + 1 || expected_previous != previous_hash {
            return Err(format!(
                "audit journal chain mismatch at line {}",
                line_index + 1
            ));
        }
        if let Some(object) = event.as_object_mut() {
            object.remove("event_hash");
        }
        let encoded = serde_json::to_vec(&event).map_err(|error| error.to_string())?;
        let computed_hash = sha256(&encoded);
        if stored_hash != computed_hash {
            return Err(format!(
                "audit journal hash mismatch at line {}",
                line_index + 1
            ));
        }
        sequence += 1;
        previous_hash = stored_hash;
    }
    Ok((sequence, previous_hash))
}

/// Compare the human-readable review history stored in the manifest with the
/// canonical events in the hash-chained journal. The chain protects the JSONL
/// file; this second check prevents an independently edited manifest history
/// from being presented as if it were the same audit trail.
fn review_events_match_manifest(
    manifest: &Value,
    audit_path: &std::path::Path,
) -> Result<bool, String> {
    let manifest_events = manifest["review_events"]
        .as_array()
        .ok_or_else(|| "manifest review_events is missing or is not an array".to_owned())?;
    let mut audit_events = Vec::new();
    if audit_path.exists() {
        let bytes = fs::read(audit_path).map_err(|error| error.to_string())?;
        for (index, line) in bytes
            .split(|byte| *byte == b'\n')
            .filter(|line| !line.is_empty())
            .enumerate()
        {
            let mut event: Value = serde_json::from_slice(line)
                .map_err(|error| format!("invalid audit event at line {}: {error}", index + 1))?;
            let object = event
                .as_object_mut()
                .ok_or_else(|| format!("audit event at line {} is not an object", index + 1))?;
            object.remove("sequence");
            object.remove("previous_hash");
            object.remove("event_hash");
            audit_events.push(event);
        }
    }
    Ok(manifest_events == &audit_events)
}

/// Ensure the current review snapshot for every record is backed by its latest
/// authenticated journal event. A valid hash chain alone is insufficient if
/// someone edits the manifest's record state independently of that journal.
fn review_records_match_audit(manifest: &Value, audit_path: &std::path::Path) -> Result<bool, String> {
    let records = manifest["records"]
        .as_array()
        .ok_or_else(|| "manifest records is missing or is not an array".to_owned())?;
    let mut manifest_sample_ids = HashSet::new();
    let mut latest_by_sample: BTreeMap<String, Value> = BTreeMap::new();
    if audit_path.exists() {
        let bytes = fs::read(audit_path).map_err(|error| error.to_string())?;
        for (index, line) in bytes
            .split(|byte| *byte == b'\n')
            .filter(|line| !line.is_empty())
            .enumerate()
        {
            let event: Value = serde_json::from_slice(line)
                .map_err(|error| format!("invalid audit event at line {}: {error}", index + 1))?;
            let sample_id = event["sample_id"]
                .as_str()
                .ok_or_else(|| format!("audit event at line {} has no sample_id", index + 1))?;
            if sample_id.trim().is_empty() {
                return Err(format!("audit event at line {} has an empty sample_id", index + 1));
            }
            latest_by_sample.insert(sample_id.to_owned(), event);
        }
    }
    for record in records {
        let sample_id = record["sample_id"]
            .as_str()
            .filter(|sample_id| !sample_id.trim().is_empty())
            .ok_or_else(|| "manifest record has no valid sample_id".to_owned())?;
        if !manifest_sample_ids.insert(sample_id.to_owned()) {
            return Ok(false);
        }
        let review = &record["review"];
        let Some(event) = latest_by_sample.get(sample_id) else {
            let status = review["status"].as_str().unwrap_or("pending");
            if status != "pending"
                || review["identity_verified"] == true
                || review["authenticated_reviewer_id"].is_string()
            {
                return Ok(false);
            }
            continue;
        };
        for (record_path, event_key) in [
            ("status", "status"),
            ("reviewer", "reviewer"),
            ("authenticated_reviewer_id", "authenticated_reviewer_id"),
            ("identity_verified", "identity_verified"),
            ("reviewed_at", "reviewed_at"),
            ("notes", "notes"),
            ("license_evidence_url", "license_evidence_url"),
            ("factuality_checked", "factuality_checked"),
            ("safety_checked", "safety_checked"),
        ] {
            if review[record_path] != event[event_key] {
                return Ok(false);
            }
        }
        if record["source_license_verified"] != event["source_license_verified"]
            || record["privacy_checked"] != event["privacy_checked"]
        {
            return Ok(false);
        }
    }
    if latest_by_sample
        .keys()
        .any(|sample_id| !manifest_sample_ids.contains(sample_id))
    {
        return Ok(false);
    }
    Ok(true)
}

fn append_review_audit(
    path: &std::path::Path,
    event: Value,
    previous: &str,
    sequence: u64,
) -> Result<String, String> {
    let mut chained = event;
    chained["sequence"] = json!(sequence);
    chained["previous_hash"] = json!(previous);
    let encoded = serde_json::to_vec(&chained).map_err(|error| error.to_string())?;
    let event_hash = sha256(&encoded);
    chained["event_hash"] = json!(event_hash);
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|error| format!("cannot open audit journal: {error}"))?;
    let original_len = file
        .metadata()
        .map_err(|error| format!("cannot inspect audit journal: {error}"))?
        .len();
    let write_result = serde_json::to_vec(&chained)
        .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error))
        .and_then(|encoded| file.write_all(&encoded))
        .and_then(|_| file.write_all(b"\n"))
        .and_then(|_| file.sync_all());
    if let Err(error) = write_result {
        drop(file);
        let rollback = OpenOptions::new()
            .write(true)
            .open(path)
            .and_then(|file| file.set_len(original_len));
        return Err(match rollback {
            Ok(()) => format!("cannot persist audit event (partial append rolled back): {error}"),
            Err(rollback_error) => format!(
                "cannot persist audit event: {error}; cannot roll back partial journal: {rollback_error}"
            ),
        });
    }
    Ok(event_hash)
}

fn review_audit_event_hash(event: &Value, previous: &str, sequence: u64) -> Result<String, String> {
    let mut chained = event.clone();
    chained["sequence"] = json!(sequence);
    chained["previous_hash"] = json!(previous);
    let encoded = serde_json::to_vec(&chained).map_err(|error| error.to_string())?;
    Ok(sha256(&encoded))
}

/// Commit the manifest and its audit event as one recoverable operation.
/// If the manifest write fails after the append-only event was persisted,
/// restore the previous manifest bytes and truncate the journal to its exact
/// previous length so the next review is not permanently locked out.
fn persist_review_transaction(
    manifest_path: &std::path::Path,
    audit_path: &std::path::Path,
    previous_manifest: &[u8],
    next_manifest: &[u8],
    audit_previous_len: u64,
) -> Result<(), String> {
    let write_manifest = |bytes: &[u8]| -> std::io::Result<()> {
        let mut file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(manifest_path)?;
        file.write_all(bytes)?;
        file.sync_all()
    };
    if let Err(write_error) = write_manifest(next_manifest) {
        let manifest_rollback = write_manifest(previous_manifest);
        let audit_rollback = OpenOptions::new()
            .write(true)
            .open(audit_path)
            .and_then(|file| file.set_len(audit_previous_len));
        return Err(format!(
            "cannot persist review manifest: {write_error}; manifest rollback: {}; audit rollback: {}",
            manifest_rollback
                .map(|_| "ok".to_owned())
                .unwrap_or_else(|error| error.to_string()),
            audit_rollback
                .map(|_| "ok".to_owned())
                .unwrap_or_else(|error| error.to_string())
        ));
    }
    Ok(())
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

/// Imported JSONL is never allowed to carry approval state into the review store.
/// Review decisions and reviewer identity must be created by the server-side
/// review workflow, not supplied by a dataset generator or upload file.
fn force_pending_review(record: &mut Value) {
    record["review"]["status"] = json!("pending");
    record["review"]["reviewer"] = json!("pending-human-review");
    record["review"]["reviewed_at"] = Value::Null;
    record["review"]["notes"] = json!("");
    record["review"]["factuality_checked"] = json!(false);
    record["review"]["safety_checked"] = json!(false);
    record["review"]["identity_verified"] = json!(false);
    if let Some(review) = record["review"].as_object_mut() {
        review.remove("authenticated_reviewer_id");
        review.remove("license_evidence_url");
    }
    record["source_license_verified"] = json!(false);
    record["privacy_checked"] = json!(false);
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

/// Reject known automated reviewer labels from the production data path.
/// This guards against accidental self-approval; it is not identity authentication.
pub(super) fn reviewer_is_manual_label(value: &str) -> bool {
    let value = value.trim();
    !value.is_empty()
        && !value
            .split(|character: char| !character.is_ascii_alphanumeric())
            .any(|token| {
                matches!(
                    token.to_ascii_lowercase().as_str(),
                    "agent"
                        | "generator"
                        | "script"
                        | "bot"
                        | "system"
                        | "assistant"
                        | "automation"
                        | "automated"
                )
            })
}

pub(super) fn instruction_evidence_is_valid(record: &Value) -> bool {
    if record.get("messages").is_some() {
        // Multi-turn examples currently have no per-turn source-span schema.
        // Keep them out of the evidence-grounded production SFT path.
        return false;
    }
    let Some(input) = record["input"].as_str() else {
        return record.get("text").is_some();
    };
    let Some(evidence) = record.get("evidence") else {
        return false;
    };
    let Some(quote) = evidence["quote"].as_str() else {
        return false;
    };
    let Some(start) = evidence["start_char"].as_u64().map(|value| value as usize) else {
        return false;
    };
    let Some(end) = evidence["end_char"].as_u64().map(|value| value as usize) else {
        return false;
    };
    let Some(source_hash) = record["source"]["content_sha256"].as_str() else {
        return false;
    };
    if source_hash.len() != 64 || !source_hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return false;
    }
    let chars: Vec<char> = input.chars().collect();
    let Some(excerpt) = chars.get(start..end) else {
        return false;
    };
    let source_text_sha256 = sha256(input.as_bytes());
    evidence["source_text_sha256"].as_str() == Some(source_text_sha256.as_str())
        && start < end
        && excerpt.iter().collect::<String>() == quote
        && record["response"]
            .as_str()
            .is_some_and(|response| response.trim() == quote)
}

fn record_is_exportable(record: &Value) -> bool {
    record["review"]["status"] == "approved"
        && reviewer_is_manual_label(record["review"]["reviewer"].as_str().unwrap_or(""))
        && record["source_license_verified"] == true
        && record["privacy_checked"] == true
        && record["review"]["factuality_checked"] == true
        && record["review"]["safety_checked"] == true
        && instruction_evidence_is_valid(record)
        && record["review"]["license_evidence_url"]
            .as_str()
            .is_some_and(|url| is_http_url(url))
        && license_is_known_open(record["source"]["license"].as_str().unwrap_or(""))
        && !looks_like_personal_data(&record_text(record))
}

fn add_review_finding(
    findings: &mut Vec<Value>,
    risk_score: &mut u32,
    code: &'static str,
    severity: &'static str,
    weight: u32,
    message: &'static str,
    action: &'static str,
) {
    *risk_score = risk_score.saturating_add(weight);
    findings.push(json!({
        "code": code,
        "severity": severity,
        "message": message,
        "recommended_action": action
    }));
}

/// Deterministic triage only. Scores are rule-based risk indicators, not
/// probabilities, legal opinions, factual verification, or human approval.
fn intelligent_review_analysis(record: &Value) -> Value {
    let mut findings = Vec::new();
    let mut risk_score = 0u32;
    let source = &record["source"];
    let review = &record["review"];
    let content = record_text(record);
    let content_len = content.chars().count();

    if !source["url"].as_str().is_some_and(is_http_url) {
        add_review_finding(
            &mut findings,
            &mut risk_score,
            "SOURCE_URL_MISSING",
            "high",
            20,
            "Không có URL nguồn HTTP(S) hợp lệ để truy xuất tài liệu gốc.",
            "Bổ sung URL chính xác và đối chiếu nội dung với tài liệu gốc.",
        );
    }
    if source["title"]
        .as_str()
        .is_none_or(|value| value.trim().is_empty())
        || source["publisher"]
            .as_str()
            .is_none_or(|value| value.trim().is_empty())
    {
        add_review_finding(
            &mut findings,
            &mut risk_score,
            "SOURCE_METADATA_INCOMPLETE",
            "medium",
            8,
            "Thiếu tiêu đề hoặc tác giả/nhà xuất bản của nguồn.",
            "Bổ sung metadata thư mục từ chính nguồn; không tự suy đoán tác giả.",
        );
    }
    if !license_is_known_open(source["license"].as_str().unwrap_or("")) {
        add_review_finding(
            &mut findings,
            &mut risk_score,
            "LICENSE_NOT_ALLOWLISTED",
            "critical",
            30,
            "License khai báo không nằm trong allowlist hiện tại hoặc chưa được khai báo.",
            "Giữ cách ly; kiểm tra điều khoản và quyền tái sử dụng của đúng tài liệu.",
        );
    }
    if record["source_license_verified"] != true {
        add_review_finding(
            &mut findings,
            &mut risk_score,
            "LICENSE_UNVERIFIED",
            "critical",
            25,
            "Chưa có xác nhận license áp dụng cho chính tài liệu này.",
            "Người có thẩm quyền phải kiểm tra license; điểm tự động không thể xác minh quyền.",
        );
    }
    if !review["license_evidence_url"]
        .as_str()
        .is_some_and(is_http_url)
    {
        add_review_finding(&mut findings, &mut risk_score, "LICENSE_EVIDENCE_MISSING", "critical", 20,
            "Thiếu URL bằng chứng license gắn với tài liệu cụ thể.",
            "Lưu bằng chứng từ trang nguồn hoặc chủ sở hữu quyền; không dùng URL license chung thay thế.");
    }
    let source_hash = source["content_sha256"].as_str().unwrap_or("");
    if source_hash.len() != 64 || !source_hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        add_review_finding(
            &mut findings,
            &mut risk_score,
            "SOURCE_HASH_INVALID",
            "high",
            15,
            "Hash nội dung nguồn thiếu hoặc không đúng định dạng SHA-256.",
            "Tạo lại hash từ bản tài liệu nguồn đã lưu và kiểm tra tính toàn vẹn.",
        );
    }
    if looks_like_personal_data(&content) {
        add_review_finding(
            &mut findings,
            &mut risk_score,
            "POSSIBLE_PERSONAL_DATA",
            "critical",
            35,
            "Heuristic phát hiện dấu hiệu dữ liệu cá nhân; đây chưa phải kết luận PII.",
            "Cách ly và rà soát thủ công; che/xóa dữ liệu nếu không có căn cứ xử lý hợp lệ.",
        );
    }
    if (record.get("instruction").is_some() || record.get("messages").is_some())
        && !instruction_evidence_is_valid(record)
    {
        add_review_finding(
            &mut findings,
            &mut risk_score,
            "INSTRUCTION_EVIDENCE_INVALID",
            "critical",
            30,
            "Câu trả lời không có evidence span hợp lệ gắn với nội dung nguồn.",
            "Kiểm tra lại nguồn, quote, offset Unicode và SHA-256; không dùng mẫu này cho SFT.",
        );
    }
    if content_len < 120 {
        add_review_finding(&mut findings, &mut risk_score, "CONTENT_TOO_SHORT", "medium", 8,
            "Nội dung ngắn, có thể không đủ ngữ cảnh hoặc giá trị học tập.",
            "Đối chiếu mục tiêu dữ liệu; bổ sung ngữ cảnh từ nguồn có quyền sử dụng hoặc loại khỏi corpus.");
    }
    let instruction = record["instruction"].as_str().unwrap_or("").to_lowercase();
    if !instruction.is_empty()
        && [
            "hãy trả lời",
            "trả lời câu hỏi",
            "dựa vào nội dung trên",
            "hãy giải thích",
        ]
        .iter()
        .any(|needle| instruction.contains(needle))
    {
        add_review_finding(&mut findings, &mut risk_score, "GENERIC_INSTRUCTION", "low", 5,
            "Instruction có dấu hiệu chung chung, ít đặc tả mục tiêu và ngữ cảnh.",
            "Người biên tập nên đánh giá độ rõ ràng, tính đa dạng và khả năng kiểm tra câu trả lời.");
    }
    if record["split_group"]
        .as_str()
        .is_none_or(|value| value.trim().is_empty())
    {
        add_review_finding(&mut findings, &mut risk_score, "SPLIT_GROUP_MISSING", "high", 12,
            "Thiếu split_group để chống rò rỉ dữ liệu theo nguồn.",
            "Gán nhóm nguồn ổn định sau khi xác minh quan hệ nguồn; không chia ngẫu nhiên theo dòng.");
    }
    let risk_score = risk_score.min(100);
    let risk_level = if risk_score >= 70 {
        "critical"
    } else if risk_score >= 40 {
        "high"
    } else if risk_score >= 20 {
        "medium"
    } else {
        "low"
    };
    let recommendation = if findings.iter().any(|item| item["severity"] == "critical") {
        "hold_and_verify"
    } else if findings.iter().any(|item| item["severity"] == "high") {
        "manual_investigation"
    } else if !findings.is_empty() {
        "human_quality_review"
    } else {
        "ready_for_human_review"
    };
    json!({
        "sample_id": record["sample_id"],
        "review_status": review["status"].as_str().unwrap_or("pending"),
        "risk_score": risk_score,
        "risk_level": risk_level,
        "recommendation": recommendation,
        "finding_count": findings.len(),
        "findings": findings,
        "automated_approval": false,
        "human_approval_required": true,
        "score_semantics": "Deterministic heuristic risk score, not a probability or legal/factual certification."
    })
}

fn review_tokens(record: &Value) -> HashSet<String> {
    const STOP_WORDS: &[&str] = &[
        "cua", "cac", "cho", "trong", "mot", "nhung", "duoc", "voi", "theo", "nay", "do", "la",
        "va", "de", "tu", "khi", "tai", "tren", "under", "the", "and", "for", "with", "from",
        "that", "this", "are", "was", "were",
    ];
    record_text(record)
        .to_lowercase()
        .split(|character: char| !character.is_alphanumeric())
        .filter(|token| token.chars().count() >= 3 && !STOP_WORDS.contains(token))
        .map(str::to_owned)
        .collect()
}

fn lexical_jaccard(left: &HashSet<String>, right: &HashSet<String>) -> f64 {
    if left.is_empty() || right.is_empty() {
        return 0.0;
    }
    let intersection = left.intersection(right).count();
    let union = left.len() + right.len() - intersection;
    intersection as f64 / union as f64
}

/// Bounded lexical near-duplicate scan. It intentionally does not claim
/// semantic equivalence; candidates are sent to a human for comparison.
fn near_duplicate_candidates(records: &[Value]) -> (Vec<Value>, usize) {
    const MAX_RECORDS_TO_SCAN: usize = 2_000;
    const SIMILARITY_THRESHOLD: f64 = 0.88;
    let scan_count = records.len().min(MAX_RECORDS_TO_SCAN);
    let token_sets = records[..scan_count]
        .iter()
        .map(review_tokens)
        .collect::<Vec<_>>();
    let mut candidates = Vec::new();
    for left_index in 0..scan_count {
        for right_index in (left_index + 1)..scan_count {
            let left = &records[left_index];
            let right = &records[right_index];
            if left["task_type"] != right["task_type"]
                || left["split_group"] == right["split_group"]
            {
                continue;
            }
            let similarity = lexical_jaccard(&token_sets[left_index], &token_sets[right_index]);
            if similarity >= SIMILARITY_THRESHOLD {
                candidates.push(json!({
                    "left_sample_id": left["sample_id"],
                    "right_sample_id": right["sample_id"],
                    "similarity": (similarity * 10_000.0).round() / 10_000.0,
                    "method": "token_set_jaccard",
                    "requires_human_comparison": true,
                    "automated_rejection": false
                }));
            }
        }
    }
    (candidates, scan_count)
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
        force_pending_review(&mut record);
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
    headers: HeaderMap,
    connect_info: Option<Extension<axum::extract::connect_info::ConnectInfo<std::net::SocketAddr>>>,
    Json(request): Json<ReviewRequest>,
) -> ApiResult {
    let _review_guard = REVIEW_WRITE_LOCK
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    if !valid_id(&id) {
        return Err(fail(StatusCode::BAD_REQUEST, "corpus_id không hợp lệ"));
    }
    let authenticated_reviewer_id = state.authenticated_reviewer(&headers);
    let local_reviewer = authenticated_reviewer_id.is_none()
        && connect_info.as_ref().is_some_and(|Extension(axum::extract::connect_info::ConnectInfo(address))| address.ip().is_loopback());
    let reviewer_id = authenticated_reviewer_id.clone().unwrap_or_else(|| {
        let account = std::env::var("USERNAME")
            .or_else(|_| std::env::var("USER"))
            .unwrap_or_else(|_| "local-account".to_owned());
        format!("local-session:{account}")
    });
    if authenticated_reviewer_id.is_none() && !local_reviewer {
        return Err(fail(
            StatusCode::FORBIDDEN,
            "Duyệt không token chỉ được phép từ kết nối loopback của máy đang chạy Hana. Kết nối từ xa cần reviewer credential riêng.",
        ));
    }
    if !matches!(
        request.status.as_str(),
        "approved" | "rejected" | "needs_revision" | "pending"
    ) || !reviewer_is_manual_label(&reviewer_id)
    {
        return Err(fail(
            StatusCode::BAD_REQUEST,
            "Trạng thái duyệt hoặc reviewer không hợp lệ",
        ));
    }
    if request.sample_id.trim().is_empty()
        || request.sample_id.chars().count() > 200
        || request
            .notes
            .as_ref()
            .is_some_and(|notes| notes.chars().count() > 4_000)
        || request
            .license_evidence_url
            .as_ref()
            .is_some_and(|url| url.chars().count() > 2_048)
    {
        return Err(fail(
            StatusCode::BAD_REQUEST,
            "sample_id, ghi chú hoặc URL bằng chứng vượt giới hạn cho phép.",
        ));
    }
    let dir = corpus_root(&state).join(&id);
    let audit_path = dir.join("review_audit.jsonl");
    let manifest_path = dir.join("manifest.json");
    let (audit_sequence, audit_tip) = read_review_audit(&audit_path).map_err(|error| {
        fail(
            StatusCode::CONFLICT,
            format!("Audit journal không hợp lệ; đã khóa thao tác duyệt: {error}"),
        )
    })?;
    let previous_manifest = fs::read(&manifest_path)
        .map_err(|_| fail(StatusCode::NOT_FOUND, "Không tìm thấy manifest corpus"))?;
    let mut manifest: Value = serde_json::from_slice(&previous_manifest)
        .map_err(|_| fail(StatusCode::CONFLICT, "Manifest corpus không phải JSON hợp lệ"))?;
    let manifest_audit_tip = manifest["last_review_audit_hash"]
        .as_str()
        .unwrap_or(AUDIT_GENESIS);
    let manifest_audit_sequence = manifest["review_audit_sequence"].as_u64().unwrap_or(0);
    if manifest_audit_tip != audit_tip || manifest_audit_sequence != audit_sequence {
        return Err(fail(
            StatusCode::CONFLICT,
            "Audit journal và manifest không đồng bộ. Đã khóa kiểm duyệt để tránh ghi đè lịch sử; cần phục hồi thủ công từ bản sao lưu.",
        ));
    }
    if !review_events_match_manifest(&manifest, &audit_path).map_err(|error| {
        fail(
            StatusCode::CONFLICT,
            format!("Không thể đối chiếu lịch sử review với audit journal: {error}"),
        )
    })? {
        return Err(fail(
            StatusCode::CONFLICT,
            "Lịch sử review trong manifest khác audit journal. Đã khóa thao tác duyệt để bảo toàn bằng chứng.",
        ));
    }
    if !review_records_match_audit(&manifest, &audit_path).map_err(|error| {
        fail(
            StatusCode::CONFLICT,
            format!("Không thể đối chiếu trạng thái bản ghi với audit journal: {error}"),
        )
    })? {
        return Err(fail(
            StatusCode::CONFLICT,
            "Trạng thái review trong manifest khác quyết định cuối cùng trong audit journal. Đã khóa thao tác duyệt để bảo toàn bằng chứng.",
        ));
    }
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
            || !instruction_evidence_is_valid(record)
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
        if local_reviewer {
            // A local desktop decision is recorded transparently, but it is
            // not treated as a cryptographically authenticated reviewer and
            // therefore cannot pass the production export gate.
        }
    }
    record["review"]["status"] = json!(request.status);
    record["review"]["reviewer"] = json!(reviewer_id);
    record["review"]["identity_verified"] = json!(!local_reviewer);
    record["review"]["authenticated_reviewer_id"] = authenticated_reviewer_id
        .as_ref()
        .map(|value| json!(value))
        .unwrap_or(Value::Null);
    record["review"]["reviewed_at"] = json!(rfc3339_now());
    record["review"]["notes"] = json!(request.notes.unwrap_or_default());
    let event = json!({
        "sample_id": record["sample_id"],
        "status": record["review"]["status"],
        "reviewer": record["review"]["reviewer"],
        "authenticated_reviewer_id": record["review"]["authenticated_reviewer_id"],
        "identity_verified": record["review"]["identity_verified"],
        "reviewed_at": record["review"]["reviewed_at"],
        "notes": record["review"]["notes"],
        "license_evidence_url": record["review"]["license_evidence_url"],
        "source_license_verified": record["source_license_verified"],
        "privacy_checked": record["privacy_checked"],
        "factuality_checked": record["review"]["factuality_checked"],
        "safety_checked": record["review"]["safety_checked"],
        "at": hana::data::versioning::unix_timestamp()
    });
    let audit_previous_len = fs::metadata(&audit_path)
        .map(|metadata| metadata.len())
        .unwrap_or(0);
    let event_hash = review_audit_event_hash(&event, &audit_tip, audit_sequence + 1)
        .map_err(|error| fail(StatusCode::INTERNAL_SERVER_ERROR, error))?;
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
        .map(|events| events.push(event.clone()));
    manifest["last_review_audit_hash"] = json!(event_hash);
    manifest["review_audit_sequence"] = json!(audit_sequence + 1);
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
    let next_manifest = serde_json::to_vec_pretty(&manifest)
        .map_err(|e| fail(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let appended_hash = append_review_audit(
        &audit_path,
        event,
        &audit_tip,
        audit_sequence + 1,
    )
    .map_err(|error| fail(StatusCode::INTERNAL_SERVER_ERROR, error))?;
    if appended_hash != event_hash {
        let rollback = OpenOptions::new()
            .write(true)
            .open(&audit_path)
            .and_then(|file| file.set_len(audit_previous_len));
        return Err(fail(
            StatusCode::CONFLICT,
            format!("Audit event hash không nhất quán; rollback: {}", rollback.map(|_| "ok".to_owned()).unwrap_or_else(|error| error.to_string())),
        ));
    }
    persist_review_transaction(
        &manifest_path,
        &audit_path,
        &previous_manifest,
        &next_manifest,
        audit_previous_len,
    )
    .map_err(|error| {
        fail(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Không thể commit quyết định kiểm duyệt; đã thử rollback để giữ audit nhất quán: {error}"),
        )
    })?;
    Ok(Json(
        json!({"corpus_id":id,"sample_id":request.sample_id,"status":request.status,"approved_count":approved,"pending_count":pending,"rejected_count":rejected,"audit_sequence":audit_sequence + 1,"audit_event_hash":event_hash}),
    ))
}

pub async fn quality(State(state): State<AppState>, Path(id): Path<String>) -> ApiResult {
    let _review_guard = REVIEW_WRITE_LOCK
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    if !valid_id(&id) {
        return Err(fail(StatusCode::BAD_REQUEST, "corpus_id không hợp lệ"));
    }
    let manifest = read_json(&corpus_root(&state).join(&id).join("manifest.json"))
        .ok_or_else(|| fail(StatusCode::NOT_FOUND, "Không tìm thấy corpus"))?;
    let records = manifest["records"]
        .as_array()
        .ok_or_else(|| fail(StatusCode::INTERNAL_SERVER_ERROR, "Manifest thiếu records"))?;
    let audit_path = corpus_root(&state).join(&id).join("review_audit.jsonl");
    let audit_integrity = read_review_audit(&audit_path);
    let audit_report = match audit_integrity {
        Ok((sequence, tip))
            if manifest["last_review_audit_hash"]
                .as_str()
                .unwrap_or(AUDIT_GENESIS)
                == tip
                && manifest["review_audit_sequence"].as_u64().unwrap_or(0) == sequence
                && review_events_match_manifest(&manifest, &audit_path).unwrap_or(false)
                && review_records_match_audit(&manifest, &audit_path).unwrap_or(false) =>
        {
            json!({
                "status": "valid",
                "sequence": sequence,
                "tip_hash": tip,
                "tamper_evident": sequence > 0
            })
        }
        Ok((sequence, tip)) => json!({
            "status": "manifest_mismatch",
            "sequence": sequence,
            "tip_hash": tip,
            "tamper_evident": false,
            "reason": "manifest metadata, review_events, or record review state differ from the audit journal"
        }),
        Err(error) => json!({
            "status": "invalid",
            "error": error,
            "tamper_evident": false
        }),
    };
    let intelligent_reviews = records
        .iter()
        .map(intelligent_review_analysis)
        .collect::<Vec<_>>();
    let mut risk_level_counts = BTreeMap::from([
        ("critical".to_owned(), 0usize),
        ("high".to_owned(), 0usize),
        ("medium".to_owned(), 0usize),
        ("low".to_owned(), 0usize),
    ]);
    let mut recommendation_counts: BTreeMap<String, usize> = BTreeMap::new();
    let unverified_approval_count = intelligent_reviews
        .iter()
        .filter(|analysis| {
            analysis["review_status"] == "approved"
                && analysis["findings"].as_array().is_some_and(|findings| {
                    findings
                        .iter()
                        .any(|finding| finding["code"] == "REVIEWER_IDENTITY_UNVERIFIED")
                })
        })
        .count();
    for analysis in &intelligent_reviews {
        *risk_level_counts
            .entry(analysis["risk_level"].as_str().unwrap_or("high").to_owned())
            .or_default() += 1;
        *recommendation_counts
            .entry(
                analysis["recommendation"]
                    .as_str()
                    .unwrap_or("manual_investigation")
                    .to_owned(),
            )
            .or_default() += 1;
    }
    let mut review_queue = intelligent_reviews.clone();
    review_queue.sort_by(|left, right| {
        right["risk_score"]
            .as_u64()
            .cmp(&left["risk_score"].as_u64())
            .then_with(|| left["sample_id"].as_str().cmp(&right["sample_id"].as_str()))
    });
    let (near_duplicate_pairs, near_duplicate_scanned_count) = near_duplicate_candidates(records);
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
    let mut instruction_evidence_invalid_count = 0usize;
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
        if record.get("instruction").is_some() || record.get("messages").is_some() {
            if !instruction_evidence_is_valid(record) {
                instruction_evidence_invalid_count += 1;
            }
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
            instruction_evidence_invalid_count > 0,
            "Instruction records have missing or invalid source evidence",
        ),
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
        "license_evidence_missing_count": evidence_missing_count,
        "instruction_evidence_invalid_count": instruction_evidence_invalid_count,
        "intelligent_review": {
            "engine": "hana_deterministic_corpus_triage_v1",
            "review_audit": audit_report,
            "analysis_count": intelligent_reviews.len(),
            "risk_level_counts": risk_level_counts,
            "recommendation_counts": recommendation_counts,
            "unverified_approval_count": unverified_approval_count,
            "priority_queue": review_queue,
            "near_duplicate_scan": {
                "method": "token_set_jaccard",
                "threshold": 0.88,
                "scanned_records": near_duplicate_scanned_count,
                "total_records": records.len(),
                "truncated": near_duplicate_scanned_count < records.len(),
                "candidate_pair_count": near_duplicate_pairs.len(),
                "candidate_pairs": near_duplicate_pairs,
                "note": "Lexical overlap only; not semantic equivalence. Candidate pairs require human comparison and are never auto-rejected."
            },
            "automated_approval": false,
            "human_approval_required": true,
            "limitations": [
                "Không xác minh pháp lý license; chỉ phát hiện metadata thiếu và đối chiếu allowlist.",
                "Reviewer token xác thực ID cấu hình cục bộ, chưa thay thế MFA hoặc hệ thống danh tính tổ chức.",
                "PII và chất lượng ngữ nghĩa chỉ được sàng lọc heuristic, cần người kiểm tra.",
                "Không thay thế kiểm chứng sự thật với nguồn độc lập hoặc chuyên gia lĩnh vực."
            ]
        },
        "privacy_checked_count": privacy_checked_count,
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

/// Build source-anchored evidence using Unicode character offsets (not byte
/// offsets), matching the validator and the JSONL schema.
fn extractive_evidence(text: &str, quote: &str) -> Option<Value> {
    if quote.trim().is_empty() {
        return None;
    }
    let start_byte = text.find(quote)?;
    let start_char = text[..start_byte].chars().count();
    let end_char = start_char + quote.chars().count();
    Some(json!({
        "quote": quote,
        "start_char": start_char,
        "end_char": end_char,
        "source_text_sha256": sha256(text.as_bytes())
    }))
}

fn extractive_instruction(title: &str) -> String {
    format!(
        "Theo tài liệu '{title}', phần mở đầu giới thiệu chủ đề bằng những thông tin nào? Hãy trả lời chỉ bằng nội dung được nêu trong ngữ cảnh, không tự bổ sung kiến thức bên ngoài. Nếu ngữ cảnh không cung cấp câu trả lời, hãy nói rõ là chưa đủ thông tin."
    )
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
        if !record_is_exportable(record) {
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
        let Some(evidence) = extractive_evidence(text, &answer) else {
            continue;
        };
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
            "instruction": extractive_instruction(title),
            "input": text,
            "response": answer,
            "evidence": evidence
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

/// Create a new pending corpus that repairs only verifiable evidence spans in
/// an existing instruction corpus. The parent source and review decisions are
/// never modified, and every repaired record remains pending human review.
pub async fn repair_sft_evidence_candidates(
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
    let validator = schema_validator().map_err(|error| fail(StatusCode::INTERNAL_SERVER_ERROR, error))?;
    let mut candidates = Vec::new();
    let mut skipped = 0usize;
    let mut seen = HashSet::new();
    for original in parent_records {
        let (Some(input), Some(response), Some(source_hash)) = (
            original["input"].as_str(),
            original["response"].as_str(),
            original["source"]["content_sha256"].as_str(),
        ) else {
            skipped += 1;
            continue;
        };
        if response.chars().count() < 20
            || source_hash.len() != 64
            || !source_hash.bytes().all(|byte| byte.is_ascii_hexdigit())
        {
            skipped += 1;
            continue;
        }
        let Some(evidence) = extractive_evidence(input, response) else {
            skipped += 1;
            continue;
        };
        let original_id = original["sample_id"].as_str().unwrap_or("source");
        let candidate_id = format!(
            "sft-repair-{}",
            &sha256(format!("{id}:{original_id}").as_bytes())[..20]
        );
        if !seen.insert(candidate_id.clone()) {
            skipped += 1;
            continue;
        }
        let mut candidate = original.clone();
        candidate["sample_id"] = json!(candidate_id);
        candidate["evidence"] = evidence;
        let mut tags = candidate["tags"].as_array().cloned().unwrap_or_default();
        if !tags
            .iter()
            .any(|tag| tag.as_str() == Some("evidence-repaired-candidate"))
        {
            tags.push(json!("evidence-repaired-candidate"));
        }
        candidate["tags"] = json!(tags);
        force_pending_review(&mut candidate);
        candidate["review"]["notes"] = json!(format!(
            "Tạo bản sao ứng viên từ {original_id}; evidence được tính lại từ response khớp chính xác trong input. Cần người duyệt kiểm tra nội dung nguồn, license, quyền riêng tư, tính chính xác và an toàn."
        ));
        if !validator.is_valid(&candidate) || !instruction_evidence_is_valid(&candidate) {
            skipped += 1;
            continue;
        }
        candidates.push(candidate);
    }
    if candidates.is_empty() {
        return Err(fail(
            StatusCode::UNPROCESSABLE_ENTITY,
            format!("Không có bản ghi nào đủ điều kiện sửa evidence; số bản ghi bỏ qua: {skipped}"),
        ));
    }

    let corpus_id = format!(
        "hana-corpus-evidence-repair-{}-{}",
        hana::data::versioning::unix_timestamp(),
        NEXT_CORPUS_ID.fetch_add(1, Ordering::Relaxed)
    );
    let dir = corpus_root(&state).join(&corpus_id);
    fs::create_dir_all(&dir)
        .map_err(|error| fail(StatusCode::INTERNAL_SERVER_ERROR, error.to_string()))?;
    let mut source_bytes = Vec::new();
    for candidate in &candidates {
        serde_json::to_writer(&mut source_bytes, candidate)
            .map_err(|error| fail(StatusCode::INTERNAL_SERVER_ERROR, error.to_string()))?;
        source_bytes.push(b'\n');
    }
    let source_hash = sha256(&source_bytes);
    let mut domain_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut task_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut privacy_flags = 0usize;
    for candidate in &candidates {
        *domain_counts
            .entry(candidate["domain"].as_str().unwrap_or("other").to_owned())
            .or_default() += 1;
        *task_counts
            .entry(candidate["task_type"].as_str().unwrap_or("contextual_qa").to_owned())
            .or_default() += 1;
        privacy_flags += usize::from(looks_like_personal_data(&record_text(candidate)));
    }
    let candidate_count = candidates.len();
    let manifest = json!({
        "corpus_id": corpus_id,
        "source_filename": format!("evidence-repair-from-{id}.jsonl"),
        "source_sha256": source_hash,
        "source_bytes": source_bytes.len(),
        "record_count": candidate_count,
        "duplicate_count": 0,
        "invalid_count": skipped,
        "domain_counts": domain_counts,
        "task_counts": task_counts,
        "privacy_flag_count": privacy_flags,
        "unverified_license_count": candidate_count,
        "nfc_warning_count": 0,
        "approved_count": 0,
        "pending_count": candidate_count,
        "rejected_count": 0,
        "status": "pending_review",
        "created_at": hana::data::versioning::unix_timestamp(),
        "parent_corpus_id": id,
        "parent_source_sha256": parent_hash,
        "derivation": {
            "method": "exact_response_span_evidence_repair_v1",
            "model_generated": false,
            "requires_manual_review": true,
            "source_immutable": true,
            "approved_count": 0,
            "skipped_count": skipped
        },
        "records": candidates,
        "review_events": []
    });
    let mut source = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(dir.join("source.jsonl"))
        .map_err(|error| fail(StatusCode::CONFLICT, error.to_string()))?;
    if let Err(error) = source.write_all(&source_bytes).and_then(|_| source.sync_all()) {
        let _ = fs::remove_file(dir.join("source.jsonl"));
        return Err(fail(StatusCode::INTERNAL_SERVER_ERROR, error.to_string()));
    }
    fs::write(
        dir.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)
            .map_err(|error| fail(StatusCode::INTERNAL_SERVER_ERROR, error.to_string()))?,
    )
    .map_err(|error| fail(StatusCode::INTERNAL_SERVER_ERROR, error.to_string()))?;
    Ok(Json(json!({
        "corpus_id": corpus_id,
        "parent_corpus_id": id,
        "record_count": candidate_count,
        "skipped_count": skipped,
        "approved_count": 0,
        "pending_count": candidate_count,
        "license_unverified_count": candidate_count,
        "privacy_flag_count": privacy_flags,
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
    let _review_guard = REVIEW_WRITE_LOCK
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    if !valid_id(&id) {
        return Err(fail(StatusCode::BAD_REQUEST, "corpus_id không hợp lệ"));
    }
    let dir = corpus_root(&state).join(&id);
    let manifest = read_json(&dir.join("manifest.json"))
        .ok_or_else(|| fail(StatusCode::NOT_FOUND, "Không tìm thấy corpus"))?;
    let audit_path = dir.join("review_audit.jsonl");
    let (audit_sequence, audit_tip) = read_review_audit(&audit_path).map_err(|error| {
        fail(
            StatusCode::CONFLICT,
            format!("Audit journal không hợp lệ; đã khóa export: {error}"),
        )
    })?;
    if manifest["last_review_audit_hash"].as_str().unwrap_or(AUDIT_GENESIS) != audit_tip
        || manifest["review_audit_sequence"].as_u64().unwrap_or(0) != audit_sequence
        || !review_events_match_manifest(&manifest, &audit_path).unwrap_or(false)
        || !review_records_match_audit(&manifest, &audit_path).unwrap_or(false)
    {
        return Err(fail(
            StatusCode::CONFLICT,
            "Lịch sử duyệt, trạng thái bản ghi và audit journal không đồng bộ; đã khóa export để bảo toàn nguồn gốc dữ liệu.",
        ));
    }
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
    let mut skipped_not_exportable = 0usize;
    for record in records {
        if record["review"]["status"] != "approved" {
            skipped += 1;
            continue;
        }
        if !record_is_exportable(record) {
            // A previous approval is not re-opened or silently upgraded here.
            // Keep this record out of the export and continue with independently
            // eligible records; the manifest reports the skipped count.
            skipped_not_exportable += 1;
            continue;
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
            sidecar.push(json!({"split":split,"row_index":row_index,"sample_id":sample_id,"turn_index":turn_index,"split_group":group,"source_sha256":source_hash,"source":record["source"],"review":record["review"],"source_license_verified":record["source_license_verified"],"privacy_checked":record["privacy_checked"],"domain":record["domain"],"task_type":record["task_type"],"license":record["source"]["license"],"reviewer":record["review"]["reviewer"],"evidence":record["evidence"]}));
        }
    }
    let total: usize = output.values().map(Vec::len).sum();
    let pretraining_total: usize = pretraining.values().map(Vec::len).sum();
    if total + pretraining_total == 0 {
        return Err(fail(
            StatusCode::CONFLICT,
            format!("Chưa có bản ghi approved đủ điều kiện export local; không tạo tệp huấn luyện. Đã bỏ qua {skipped} mẫu chưa duyệt và {skipped_not_exportable} mẫu approved không đạt kiểm tra license, quyền riêng tư, an toàn, bằng chứng hoặc chất lượng dữ liệu."),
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
    if total == 0 && pretraining_total == 0 {
        return Err(fail(
            StatusCode::UNPROCESSABLE_ENTITY,
            format!("Không có bản ghi nào đủ điều kiện export local. Đã bỏ qua {skipped} bản ghi chưa duyệt và {skipped_not_exportable} bản ghi đã duyệt nhưng không đạt kiểm tra license, privacy, safety, evidence hoặc chất lượng nội dung. Reviewer identity không phải điều kiện của chế độ huấn luyện local."),
        ));
    }
    let export_manifest = json!({"export_id":export_id,"corpus_id":id,"source_sha256":source_hash,"export_mode":"local_development_unverified_reviewer","reviewer_identity_gate":"disabled_for_local_training_only","seed":seed,"split_strategy":"stable hash of split_group; 80/10/10 buckets","counts":split_counts,"total_examples":total,"pretraining_counts":pretraining_counts,"pretraining_total_documents":pretraining_total,"skipped_not_approved":skipped,"skipped_approved_not_exportable":skipped_not_exportable,"format":{"instruction":"string","input":"string","response":"string"},"pretraining_format":{"text":"string"},"sidecar":"sidecar.jsonl","pretraining_sidecar":"pretrain_sidecar.jsonl","files_sha256":files_sha256,"created_at":hana::data::versioning::unix_timestamp()});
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
        append_review_audit, force_pending_review, instruction_evidence_is_valid,
        intelligent_review_analysis, looks_like_personal_data, near_duplicate_candidates,
        normalize_record_text, persist_review_transaction, read_review_audit,
        record_is_exportable, review_events_match_manifest, review_records_match_audit,
        reviewer_is_manual_label,
        schema_validator, AUDIT_GENESIS,
    };
    use serde_json::json;
    use std::collections::HashSet;
    use std::fs;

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
    fn instruction_schema_requires_source_anchored_evidence() {
        let validator = schema_validator().unwrap();
        let input = "M?t t?i li?u ngu?n d?ng ?? ki?m tra c?u h?i v? c?u tr? l?i c? b?ng ch?ng.";
        let quote = "M?t t?i li?u ngu?n d?ng";
        let start = input.find(quote).unwrap();
        let mut record = json!({
            "sample_id":"grounded-qa-001","language":"vi","domain":"education",
            "task_type":"instruction_qa","difficulty":"basic","tags":["grounded"],
            "source":{"title":"Ngu?n ki?m th?","publisher":"Nh? xu?t b?n","url":"https://example.org/source","license":"CC-BY-4.0","license_url":"https://creativecommons.org/licenses/by/4.0/","accessed_at":"2026-12-28","content_sha256":"a".repeat(64)},
            "review":{"status":"pending","reviewer":"pending-human-review","reviewed_at":null},
            "privacy_checked":false,"source_license_verified":false,"split_group":"source-group-001",
            "instruction":"H?y tr? l?i theo ngu?n.","input":input,"response":quote,
            "evidence":{"quote":quote,"start_char":input[..start].chars().count(),"end_char":input[..start].chars().count()+quote.chars().count(),"source_text_sha256":super::sha256(input.as_bytes())}
        });
        assert!(validator.is_valid(&record));
        record.as_object_mut().unwrap().remove("evidence");
        assert!(!validator.is_valid(&record));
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
    fn automated_reviewer_labels_cannot_approve_production_corpus_records() {
        assert!(reviewer_is_manual_label("Nguyen Van A"));
        assert!(reviewer_is_manual_label("reviewer-01"));
        for label in [
            "opencode-agent",
            "review-bot",
            "extractive-candidate-generator-v1",
            "system",
            "assistant",
            "automated-review",
        ] {
            assert!(
                !reviewer_is_manual_label(label),
                "label should be rejected: {label}"
            );
        }
    }

    #[test]
    fn instruction_evidence_must_match_exact_source_quote_and_hash() {
        let input = "Hana h?c c?ch tr? l?i d?a tr?n t?i li?u c? d?n ch?ng.";
        let quote = "Hana h?c c?ch tr? l?i";
        let start = input.find(quote).unwrap();
        let start_char = input[..start].chars().count();
        let record = json!({
            "source": {"content_sha256": super::sha256(b"full original source document")},
            "input": input,
            "response": quote,
            "evidence": {
                "quote": quote,
                "start_char": start_char,
                "end_char": start_char + quote.chars().count(),
                "source_text_sha256": super::sha256(input.as_bytes())
            }
        });
        assert!(instruction_evidence_is_valid(&record));
        let mut tampered = record.clone();
        tampered["evidence"]["quote"] = json!("N?i dung kh?ng c? trong ngu?n");
        assert!(!instruction_evidence_is_valid(&tampered));
        let mut wrong_hash = record.clone();
        wrong_hash["evidence"]["source_text_sha256"] = json!("0".repeat(64));
        assert!(!instruction_evidence_is_valid(&wrong_hash));
        let mut invalid_source_hash = record.clone();
        invalid_source_hash["source"]["content_sha256"] = json!("not-a-sha256");
        assert!(!instruction_evidence_is_valid(&invalid_source_hash));
    }

    #[test]
    fn derived_sft_evidence_uses_unicode_character_offsets_and_exact_hash() {
        let input = "Tiếng Việt: Trường học là cơ sở giáo dục. Hana phải giữ đúng dấu tiếng Việt.";
        let quote = "Trường học là cơ sở giáo dục.";
        let evidence = super::extractive_evidence(input, quote).unwrap();
        let record = json!({
            "source": {"content_sha256": super::sha256(input.as_bytes())},
            "input": input,
            "response": quote,
            "evidence": evidence
        });
        assert!(instruction_evidence_is_valid(&record));
        assert_eq!(record["evidence"]["start_char"], 12);
        assert_eq!(record["evidence"]["end_char"], 12 + quote.chars().count());
        assert!(super::extractive_evidence(input, "câu không có trong nguồn").is_none());
    }

    #[test]
    fn derived_sft_instruction_is_a_direct_question_and_sets_grounding_boundary() {
        let instruction = super::extractive_instruction("Trường học");
        assert!(instruction.contains("những thông tin nào?"));
        assert!(instruction.contains("chưa đủ thông tin"));
        assert!(instruction.contains("Trường học"));
        assert!(instruction.contains("không tự bổ sung kiến thức bên ngoài"));
    }

    #[test]
    fn local_export_requires_approval_and_data_quality_gates_but_not_reviewer_identity() {
        let mut record = json!({
            "sample_id": "approved-record-001",
            "review": {
                "status": "approved",
                "reviewer": "human-reviewer-01",
                "identity_verified": true,
                "authenticated_reviewer_id": "reviewer-id-001",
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

        let mut automated_review = record.clone();
        automated_review["review"]["reviewer"] = json!("opencode-agent");
        assert!(!record_is_exportable(&automated_review));

        let mut unverified_identity = record.clone();
        unverified_identity["review"]["identity_verified"] = json!(false);
        unverified_identity["review"].as_object_mut().unwrap().remove("authenticated_reviewer_id");
        assert!(record_is_exportable(&unverified_identity));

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

    #[test]
    fn intelligent_review_flags_unverified_license_and_never_approves() {
        let record = json!({
            "sample_id":"triage-001",
            "domain":"education",
            "task_type":"pretraining_text",
            "source":{"title":"Tài liệu thử","publisher":"Nguồn thử","url":"https://example.org/source","license":"unknown","content_sha256":"a".repeat(64)},
            "review":{"status":"pending","reviewer":"pending"},
            "source_license_verified":false,
            "privacy_checked":false,
            "split_group":"source-001",
            "text":"Đây là nội dung thử nghiệm đủ dài để kiểm tra bộ sàng lọc dữ liệu và phát hiện license chưa được xác minh trước khi đưa vào huấn luyện."
        });
        let analysis = intelligent_review_analysis(&record);
        assert_eq!(analysis["sample_id"], "triage-001");
        assert_eq!(analysis["recommendation"], "hold_and_verify");
        assert_eq!(analysis["automated_approval"], false);
        assert_eq!(analysis["human_approval_required"], true);
        assert!(analysis["risk_score"].as_u64().unwrap() >= 70);
        assert!(analysis["findings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|item| item["code"] == "LICENSE_UNVERIFIED"));
    }

    #[test]
    fn imported_approval_and_reviewer_identity_are_always_reset() {
        let mut record = json!({
            "review": {
                "status":"approved",
                "reviewer":"Human Reviewer",
                "reviewed_at":"2026-12-28T00:00:00Z",
                "identity_verified":true,
                "authenticated_reviewer_id":"spoofed-user",
                "license_evidence_url":"https://example.org/license",
                "factuality_checked":true,
                "safety_checked":true
            },
            "source_license_verified":true,
            "privacy_checked":true
        });
        force_pending_review(&mut record);
        assert_eq!(record["review"]["status"], "pending");
        assert_eq!(record["review"]["reviewer"], "pending-human-review");
        assert_eq!(record["review"]["identity_verified"], false);
        assert!(record["review"].get("authenticated_reviewer_id").is_none());
        assert!(record["review"].get("license_evidence_url").is_none());
        assert_eq!(record["source_license_verified"], false);
        assert_eq!(record["privacy_checked"], false);
    }

    #[test]
    fn near_duplicate_scan_flags_cross_source_lexical_overlap_only() {
        let records = vec![
            json!({"sample_id":"sample-a","task_type":"pretraining_text","split_group":"source-a","text":"Hệ thống quản lý dữ liệu tiếng Việt cần kiểm tra nguồn, giấy phép và bằng chứng trước khi huấn luyện mô hình."}),
            json!({"sample_id":"sample-b","task_type":"pretraining_text","split_group":"source-b","text":"Hệ thống quản lý dữ liệu tiếng Việt cần kiểm tra nguồn, giấy phép và bằng chứng trước khi huấn luyện mô hình."}),
            json!({"sample_id":"sample-c","task_type":"pretraining_text","split_group":"source-a","text":"Hệ thống quản lý dữ liệu tiếng Việt cần kiểm tra nguồn, giấy phép và bằng chứng trước khi huấn luyện mô hình."}),
        ];
        let (pairs, scanned) = near_duplicate_candidates(&records);
        assert_eq!(scanned, 3);
        assert_eq!(pairs.len(), 2);
        let pair_ids = pairs
            .iter()
            .map(|pair| {
                (
                    pair["left_sample_id"].as_str().unwrap(),
                    pair["right_sample_id"].as_str().unwrap(),
                )
            })
            .collect::<HashSet<_>>();
        assert!(pair_ids.contains(&("sample-a", "sample-b")));
        assert!(pair_ids.contains(&("sample-b", "sample-c")));
        assert!(!pair_ids.contains(&("sample-a", "sample-c")));
        assert!(pairs.iter().all(|pair| pair["automated_rejection"] == false));
    }

    #[test]
    fn reviewer_audit_chain_detects_tampering_and_sequence_gaps() {
        let path = std::env::temp_dir().join(format!(
            "hana-review-audit-test-{}.jsonl",
            super::NEXT_EXPORT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let _ = fs::remove_file(&path);
        let event_one =
            json!({"sample_id":"sample-1","status":"needs_revision","reviewer_id":"reviewer-1"});
        let hash_one = append_review_audit(&path, event_one, AUDIT_GENESIS, 1).unwrap();
        let event_two =
            json!({"sample_id":"sample-1","status":"approved","reviewer_id":"reviewer-2"});
        let _hash_two = append_review_audit(&path, event_two, &hash_one, 2).unwrap();
        let (sequence, tip) = read_review_audit(&path).unwrap();
        assert_eq!(sequence, 2);
        assert_ne!(tip, AUDIT_GENESIS);

        let mut lines = fs::read_to_string(&path).unwrap();
        lines = lines.replace("needs_revision", "rejected");
        fs::write(&path, lines).unwrap();
        assert!(read_review_audit(&path).is_err());
        let _ = fs::remove_file(path);
    }

    #[test]
    fn manifest_review_history_must_match_hash_chained_audit_events() {
        let path = std::env::temp_dir().join(format!(
            "hana-review-history-test-{}.jsonl",
            super::NEXT_EXPORT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let _ = fs::remove_file(&path);
        let event = json!({
            "sample_id":"sample-1",
            "status":"needs_revision",
            "reviewer":"reviewer-1",
            "notes":"Cần kiểm tra lại nguồn"
        });
        append_review_audit(&path, event.clone(), AUDIT_GENESIS, 1).unwrap();
        let manifest = json!({"review_events":[event]});
        assert!(review_events_match_manifest(&manifest, &path).unwrap());

        let tampered_manifest = json!({
            "review_events":[{
                "sample_id":"sample-1",
                "status":"approved",
                "reviewer":"reviewer-1",
                "notes":"Cần kiểm tra lại nguồn"
            }]
        });
        assert!(!review_events_match_manifest(&tampered_manifest, &path).unwrap());
        assert!(!review_events_match_manifest(&json!({"review_events":[]}), &path).unwrap());
        let _ = fs::remove_file(path);
    }

    #[test]
    fn approved_record_state_must_match_latest_authenticated_audit_event() {
        let path = std::env::temp_dir().join(format!(
            "hana-review-record-state-test-{}.jsonl",
            super::NEXT_EXPORT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let event = json!({
            "sample_id":"sample-1",
            "status":"approved",
            "reviewer":"reviewer-1",
            "authenticated_reviewer_id":"reviewer-1",
            "identity_verified":true,
            "reviewed_at":"2026-12-28T10:00:00Z",
            "notes":"Đã kiểm tra",
            "license_evidence_url":"https://example.org/license",
            "source_license_verified":true,
            "privacy_checked":true,
            "factuality_checked":true,
            "safety_checked":true,
            "at":1798452000
        });
        append_review_audit(&path, event.clone(), AUDIT_GENESIS, 1).unwrap();
        let record = json!({
            "sample_id":"sample-1",
            "source_license_verified":true,
            "privacy_checked":true,
            "review": {
                "status":"approved",
                "reviewer":"reviewer-1",
                "authenticated_reviewer_id":"reviewer-1",
                "identity_verified":true,
                "reviewed_at":"2026-12-28T10:00:00Z",
                "notes":"Đã kiểm tra",
                "license_evidence_url":"https://example.org/license",
                "factuality_checked":true,
                "safety_checked":true
            }
        });
        let manifest = json!({"records":[record.clone()]});
        assert!(review_records_match_audit(&manifest, &path).unwrap());

        let mut tampered = record;
        tampered["review"]["reviewer"] = json!("another-reviewer");
        assert!(!review_records_match_audit(&json!({"records":[tampered]}), &path).unwrap());
        assert!(!review_records_match_audit(
            &json!({"records":[{"sample_id":"legacy-approved","review":{"status":"approved"}}]}),
            &std::env::temp_dir().join("hana-nonexistent-review-audit.jsonl")
        ).unwrap());
        assert!(!review_records_match_audit(
            &json!({"records":[{"sample_id":"legacy-rejected","review":{"status":"rejected"}}]}),
            &std::env::temp_dir().join("hana-nonexistent-review-audit.jsonl")
        ).unwrap());
        assert!(!review_records_match_audit(
            &json!({"records":[
                {"sample_id":"duplicate","review":{"status":"pending"}},
                {"sample_id":"duplicate","review":{"status":"pending"}}
            ]}),
            &std::env::temp_dir().join("hana-nonexistent-review-audit.jsonl")
        ).unwrap());
        assert!(!review_records_match_audit(
            &json!({"records":[]}),
            &path
        ).unwrap());
        let _ = fs::remove_file(path);
    }

    #[test]
    fn failed_manifest_commit_rolls_back_the_appended_audit_event() {
        let root = std::env::temp_dir().join(format!(
            "hana-review-transaction-test-{}",
            super::NEXT_EXPORT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        fs::create_dir_all(&root).unwrap();
        let audit_path = root.join("review_audit.jsonl");
        let manifest_path = root.join("manifest.json");
        fs::create_dir(&manifest_path).unwrap(); // Force manifest persistence to fail.
        let event = json!({"sample_id":"sample-1","status":"approved"});
        append_review_audit(&audit_path, event, AUDIT_GENESIS, 1).unwrap();

        assert!(persist_review_transaction(
            &manifest_path,
            &audit_path,
            b"previous manifest",
            b"next manifest",
            0,
        )
        .is_err());
        assert_eq!(fs::metadata(&audit_path).unwrap().len(), 0);
        assert_eq!(read_review_audit(&audit_path).unwrap(), (0, AUDIT_GENESIS.to_owned()));

        fs::remove_dir_all(root).unwrap();
    }
}

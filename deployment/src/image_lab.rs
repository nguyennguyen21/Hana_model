//! Authenticated image lab API: synthetic PNG datasets, from-scratch image
//! classifier training/prediction, from-scratch class-conditional VAE training,
//! sample generation and safe image preview/serving.
//!
//! All training and generation runs inside `spawn_blocking`; only one image job
//! may run at a time. User-supplied paths are restricted to safe, root-relative
//! paths and generated files are addressed by plain file names only.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Component, Path};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::{Path as AxumPath, Query, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use hana::image::{
    classify_image, decode_image, generate_images, generate_synthetic_images, inspect_image,
    load_image_dataset, train_image_classifier, train_vae, ImageClassifierCheckpoint,
    ImageClassifierConfig, ImageFormat, ImageLimits, SyntheticImageConfig, VaeCheckpoint,
    VaeGenerateConfig, VaeTrainConfig, SYNTHETIC_CLASSES,
};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::{ApiError, AppState};

const DATASET_REL: &str = "data/raw/images/shapes";
const UPLOADS_REL: &str = "data/raw/images/uploads";
const CLASSIFIER_CHECKPOINT_REL: &str = "models/image/shapes-classifier.json";
const CLASSIFIER_REPORT_REL: &str = "reports/images/shapes-classifier.json";
const VAE_CHECKPOINT_REL: &str = "models/image/shapes-vae.json";
const VAE_REPORT_REL: &str = "reports/images/shapes-vae.json";
const CLASSIFIER_AUTO_REL: &str = "reports/images/shapes-classifier-auto.json";
const VAE_AUTO_REL: &str = "reports/images/shapes-vae-auto.json";
const DATASET_AUTO_REL: &str = "reports/images/shapes-dataset-auto.json";
const GENERATE_AUTO_REL: &str = "reports/images/generated-auto.json";
const GENERATED_REL: &str = "reports/images/generated";
const MAX_DATASET_PREVIEW_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_IMAGE_UPLOAD_BYTES: usize = 16 * 1024 * 1024;
static UPLOAD_TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct ImageJobGuard {
    flag: Arc<AtomicBool>,
}

impl ImageJobGuard {
    fn acquire(state: &AppState) -> Result<Self, ApiError> {
        let flag = state.image_job_flag();
        flag.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map(|_| Self { flag })
            .map_err(|_| {
                ApiError::new(
                    StatusCode::CONFLICT,
                    "Another image job is already running; wait for it to finish",
                )
            })
    }
}

impl Drop for ImageJobGuard {
    fn drop(&mut self) {
        self.flag.store(false, Ordering::Release);
    }
}

fn read_json(path: &Path) -> Option<Value> {
    serde_json::from_slice(&fs::read(path).ok()?).ok()
}

fn safe_relative_string(raw: &str, field: &str) -> Result<String, ApiError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(ApiError::bad_request(format!("{field} must not be empty")));
    }
    if trimmed.len() > 512 || trimmed.contains('\0') {
        return Err(ApiError::bad_request(format!(
            "{field} is too long or contains NUL"
        )));
    }
    let path = Path::new(trimmed);
    if path.is_absolute()
        || !path
            .components()
            .all(|component| matches!(component, Component::Normal(_) | Component::CurDir))
    {
        return Err(ApiError::bad_request(format!(
            "{field} must be a plain relative path inside the workspace"
        )));
    }
    Ok(trimmed.to_string())
}

fn upload_limits() -> ImageLimits {
    let mut limits = ImageLimits::default();
    limits.max_file_bytes = MAX_IMAGE_UPLOAD_BYTES as u64;
    limits
}

fn parse_upload_filename(raw: &str) -> Result<String, ApiError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(ApiError::bad_request("filename must not be empty"));
    }
    if trimmed.len() > 160
        || trimmed.contains('\0')
        || trimmed.contains('/')
        || trimmed.contains('\\')
    {
        return Err(ApiError::bad_request(
            "filename must be a plain file name without path separators",
        ));
    }
    let path = Path::new(trimmed);
    let extension = path
        .extension()
        .and_then(|value| value.to_str())
        .map(|value| value.to_ascii_lowercase())
        .unwrap_or_default();
    if !matches!(extension.as_str(), "png" | "jpg" | "jpeg" | "bmp") {
        return Err(ApiError::bad_request(
            "Only PNG, JPEG and BMP image uploads are supported",
        ));
    }
    let raw_stem = path
        .file_stem()
        .and_then(|value| value.to_str())
        .unwrap_or("");
    let stem: String = raw_stem
        .chars()
        .map(|ch| {
            let lower = ch.to_ascii_lowercase();
            if lower.is_ascii_alphanumeric() || lower == '_' || lower == '-' {
                lower
            } else {
                '_'
            }
        })
        .collect();
    let stem = stem.trim_matches('_');
    let stem: String = stem.chars().take(32).collect();
    let stem = stem.trim_matches('_');
    if stem.is_empty() {
        Ok("image".to_string())
    } else {
        Ok(stem.to_string())
    }
}

fn validate_dataset_class(raw: &str) -> Result<String, ApiError> {
    let class = raw.trim();
    let valid = !class.is_empty()
        && class.len() <= 32
        && class.bytes().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_' || byte == b'-'
        });
    if !valid {
        return Err(ApiError::bad_request(
            "class must match [a-z0-9_-]{1,32} (lowercase letters, digits, _ or -)",
        ));
    }
    Ok(class.to_string())
}

struct StoredUpload {
    file: String,
    sha256: String,
    width: u32,
    height: u32,
}

/// Validate an uploaded image by bounded preflight + pixel decode, then store it
/// under `dir` with a content-addressed, sanitized file name. The client file
/// name is never used as a path component.
fn store_image_upload(
    dir: &Path,
    filename: &str,
    body: &[u8],
    limits: ImageLimits,
) -> Result<StoredUpload, ApiError> {
    let stem = parse_upload_filename(filename)?;
    if body.is_empty() {
        return Err(ApiError::bad_request("Uploaded image is empty"));
    }
    if body.len() > MAX_IMAGE_UPLOAD_BYTES {
        return Err(ApiError::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "Uploaded image exceeds the 16 MiB limit",
        ));
    }
    fs::create_dir_all(dir).map_err(ApiError::internal)?;
    let temp = dir.join(format!(
        ".upload-{}-{}.tmp",
        std::process::id(),
        UPLOAD_TEMP_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    fs::write(&temp, body).map_err(ApiError::internal)?;
    let prepared = (|| -> Result<(String, u32, u32), ApiError> {
        let inspection = inspect_image(&temp, limits)
            .map_err(|error| ApiError::bad_request(format!("Invalid image upload: {error:#}")))?;
        let extension = match inspection.format {
            Some(ImageFormat::Png) => "png",
            Some(ImageFormat::Jpeg) => "jpg",
            Some(ImageFormat::Bmp) => "bmp",
            _ => {
                return Err(ApiError::bad_request(
                    "Only decodable PNG, JPEG and BMP image uploads are supported",
                ));
            }
        };
        let decoded = decode_image(&temp, limits)
            .map_err(|error| ApiError::bad_request(format!("Invalid image upload: {error:#}")))?;
        Ok((extension.to_string(), decoded.width, decoded.height))
    })();
    let (extension, width, height) = match prepared {
        Ok(value) => value,
        Err(error) => {
            let _ = fs::remove_file(&temp);
            return Err(error);
        }
    };
    let sha256 = format!("{:x}", Sha256::digest(body));
    let file = format!("{stem}_{}.{extension}", &sha256[..12]);
    let final_path = dir.join(&file);
    if final_path.is_file() {
        let _ = fs::remove_file(&temp);
    } else if let Err(error) = fs::rename(&temp, &final_path) {
        let _ = fs::remove_file(&temp);
        if !final_path.is_file() {
            return Err(ApiError::internal(format!(
                "Cannot store uploaded image: {error}"
            )));
        }
    }
    Ok(StoredUpload {
        file,
        sha256,
        width,
        height,
    })
}

fn read_uploads(dataset_dir: &Path) -> Value {
    match fs::read(dataset_dir.join("uploads.json")) {
        Ok(bytes) => serde_json::from_slice::<Value>(&bytes).unwrap_or_else(|_| json!([])),
        Err(_) => json!([]),
    }
}

fn record_dataset_upload(dataset_dir: &Path, entry: &Value) -> Result<usize, ApiError> {
    let uploads_path = dataset_dir.join("uploads.json");
    let mut entries: Vec<Value> = match fs::read(&uploads_path) {
        Ok(bytes) => serde_json::from_slice(&bytes).map_err(|error| {
            ApiError::internal(format!(
                "Existing uploads.json is not valid JSON; refusing to overwrite: {error}"
            ))
        })?,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(error) => return Err(ApiError::internal(error)),
    };
    let path = entry["path"].as_str().unwrap_or_default();
    entries.retain(|item| item["path"].as_str() != Some(path));
    entries.push(entry.clone());
    hana::utils::io::write_json(&uploads_path, &entries).map_err(ApiError::internal)?;
    Ok(entries.len())
}

fn image_content_type(path: &Path) -> Option<&'static str> {
    let ext = path
        .extension()
        .and_then(|value| value.to_str())?
        .to_ascii_lowercase();
    match ext.as_str() {
        "png" => Some("image/png"),
        "jpg" | "jpeg" => Some("image/jpeg"),
        "bmp" => Some("image/bmp"),
        _ => None,
    }
}

fn image_response(
    bytes: Bytes,
    content_type: &'static str,
    cache_control: &'static str,
) -> Response {
    let mut response = bytes.into_response();
    response
        .headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    response.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static(cache_control),
    );
    response
}

fn limitations() -> Value {
    json!([
        "Chỉ giải mã pixel PNG/JPEG/BMP (tối đa 64 MiB, 20.000 px mỗi chiều). GIF/WebP/TIFF hiện chỉ được preflight header.",
        "Classifier ảnh là MLP một lớp ẩn trên ảnh xám 8–64 px tự khởi tạo trọng số; không dùng CNN, augmentation hay pretrained weights.",
        "Generator là class-conditional VAE nhỏ viết từ đầu: ảnh sinh ra ở độ phân giải thấp (mặc định 16x16, phóng nearest-neighbor khi lưu), thường mờ/đơn giản và chỉ phản ánh phân bố của thư mục huấn luyện.",
        "Đây không phải text-to-image hay photo generator; chưa có dataset ảnh thật, dataset mặc định là ảnh hình học tổng hợp circle/square/cross.",
        "Ảnh tải lên (tối đa 16 MiB/ảnh, chỉ PNG/JPEG/BMP) được decode kiểm tra rồi lưu trong workspace; hệ thống không kiểm duyệt nội dung ảnh, không xóa ảnh cũ và không tự tách dữ liệu theo nguồn gốc.",
        "Ảnh sinh ra và dự đoán phải được người dùng kiểm tra trước khi dùng chính thức."
    ])
}

fn defaults() -> Value {
    json!({
        "dataset": {
            "classes": SYNTHETIC_CLASSES,
            "per_class": 24,
            "image_size": 32,
            "seed": 42,
        },
        "classifier": {
            "epochs": 30,
            "image_size": 16,
            "hidden_size": 32,
            "learning_rate": 0.01,
            "batch_size": 16,
            "l2": 0.0001,
            "val_fraction": 0.2,
            "seed": 42,
        },
        "vae": {
            "epochs": 25,
            "image_size": 16,
            "hidden_size": 48,
            "latent_dim": 6,
            "learning_rate": 0.01,
            "beta": 0.02,
            "batch_size": 16,
            "val_fraction": 0.2,
            "seed": 42,
        },
        "generate": {
            "samples_per_class": 2,
            "scale": 4,
            "seed": 42,
        },
    })
}

fn classifier_summary(root: &Path) -> Value {
    let checkpoint_path = root.join(CLASSIFIER_CHECKPOINT_REL);
    let report_path = root.join(CLASSIFIER_REPORT_REL);
    let checkpoint = read_json(&checkpoint_path);
    json!({
        "checkpoint_path": CLASSIFIER_CHECKPOINT_REL,
        "checkpoint_exists": checkpoint_path.is_file(),
        "metadata": checkpoint.as_ref().and_then(|value| value.get("metadata")).cloned(),
        "report_path": CLASSIFIER_REPORT_REL,
        "report": read_json(&report_path),
        "auto_config": read_json(&root.join(CLASSIFIER_AUTO_REL)),
    })
}

fn vae_summary(root: &Path) -> Value {
    let checkpoint_path = root.join(VAE_CHECKPOINT_REL);
    let report_path = root.join(VAE_REPORT_REL);
    let checkpoint = read_json(&checkpoint_path);
    json!({
        "checkpoint_path": VAE_CHECKPOINT_REL,
        "checkpoint_exists": checkpoint_path.is_file(),
        "metadata": checkpoint.as_ref().and_then(|value| value.get("metadata")).cloned(),
        "report_path": VAE_REPORT_REL,
        "report": read_json(&report_path),
        "auto_config": read_json(&root.join(VAE_AUTO_REL)),
    })
}

/// `GET /api/images` — image lab status, artifacts and honest limitations.
pub async fn status(State(state): State<AppState>) -> Json<Value> {
    let dataset_dir = state.root.join(DATASET_REL);
    let uploads = read_uploads(&dataset_dir);
    let uploaded_count = uploads.as_array().map(|items| items.len()).unwrap_or(0);
    let generated_manifest = read_json(&state.root.join(GENERATED_REL).join("manifest.json"));
    let hardware = super::auto_tune::hardware_profile();
    let hint = super::auto_tune::ImageDatasetHint::from_dir(&dataset_dir);
    let hint = if hint.images == 0 {
        super::auto_tune::ImageDatasetHint::synthetic_default()
    } else {
        hint
    };
    Json(json!({
        "dataset": {
            "path": DATASET_REL,
            "exists": dataset_dir.is_dir(),
            "manifest": read_json(&dataset_dir.join("manifest.json")),
            "uploads": uploads,
            "uploaded_count": uploaded_count,
            "max_upload_bytes": MAX_IMAGE_UPLOAD_BYTES,
            "class_count": hint.classes,
            "image_count": hint.images,
        },
        "classifier": classifier_summary(&state.root),
        "vae": vae_summary(&state.root),
        "generated": generated_manifest,
        "dataset_auto_config": read_json(&state.root.join(DATASET_AUTO_REL)),
        "generate_auto_config": read_json(&state.root.join(GENERATE_AUTO_REL)),
        "generated_path": GENERATED_REL,
        "defaults": defaults(),
        "hardware": hardware,
        "job": { "running": state.image_job_flag().load(Ordering::Acquire) },
        "auto_previews": {
            "dataset": super::auto_tune::preview_value(super::auto_tune::WORKLOAD_IMAGE_DATASET, &hardware, None),
            "classifier": super::auto_tune::preview_value(super::auto_tune::WORKLOAD_IMAGE_CLASSIFIER, &hardware, Some(&hint)),
            "vae": super::auto_tune::preview_value(super::auto_tune::WORKLOAD_IMAGE_VAE, &hardware, Some(&hint)),
            "generate": super::auto_tune::preview_value(super::auto_tune::WORKLOAD_IMAGE_GENERATE, &hardware, Some(&hint)),
        },
        "limitations": limitations(),
        "supported_decode_formats": ["png", "jpeg", "bmp"],
        "preflight_only_formats": ["gif", "webp", "tiff"],
    }))
}

#[derive(Debug, Deserialize)]
pub struct DatasetRequest {
    pub classes: Option<Vec<String>>,
    pub per_class: Option<usize>,
    pub image_size: Option<usize>,
    pub seed: Option<u64>,
    pub auto: Option<bool>,
}

/// `POST /api/images/dataset` — render a deterministic synthetic PNG dataset.
pub async fn make_dataset(
    State(state): State<AppState>,
    Json(payload): Json<DatasetRequest>,
) -> Result<Json<Value>, ApiError> {
    let _guard = ImageJobGuard::acquire(&state)?;
    let default = SyntheticImageConfig::default();
    let hardware = super::auto_tune::hardware_profile();
    let (computed, rationale) = super::auto_tune::tune_image_dataset(&hardware);
    let auto_enabled = payload.auto.unwrap_or(true);
    let classes = match payload.classes {
        Some(classes) if classes.is_empty() => {
            return Err(ApiError::bad_request("classes must not be empty"));
        }
        Some(classes) => classes,
        None => default.classes,
    };
    let class_count = classes.len();
    let per_class = payload.per_class.unwrap_or(if auto_enabled {
        computed.per_class
    } else {
        default.per_class
    });
    let image_size = payload.image_size.unwrap_or(if auto_enabled {
        computed.image_size
    } else {
        default.image_size
    });
    let seed = payload.seed.unwrap_or(if auto_enabled {
        computed.seed
    } else {
        default.seed
    });
    let selected_value = json!({ "classes": classes, "per_class": per_class, "image_size": image_size, "seed": seed });
    let config = SyntheticImageConfig {
        out_dir: state.root.join(DATASET_REL),
        classes: serde_json::from_value(selected_value["classes"].clone())
            .map_err(ApiError::internal)?,
        per_class,
        image_size,
        seed,
    };
    let manifest = tokio::task::spawn_blocking(move || generate_synthetic_images(&config))
        .await
        .map_err(|error| ApiError::internal(format!("image dataset task failed: {error}")))?
        .map_err(ApiError::bad_request)?;
    let overrides = if auto_enabled {
        ["per_class", "image_size", "seed"]
            .iter()
            .filter(|key| match **key {
                "per_class" => payload.per_class.is_some(),
                "image_size" => payload.image_size.is_some(),
                "seed" => payload.seed.is_some(),
                _ => false,
            })
            .map(|key| format!("{key}: giá trị gửi lên ghi đè Auto Tune"))
            .collect()
    } else {
        vec!["Auto Tune đã tắt; dùng thông số mặc định/thủ công".to_string()]
    };
    let auto_value = if auto_enabled {
        super::auto_tune::AutoReport::new(
            super::auto_tune::WORKLOAD_IMAGE_DATASET,
            &hardware,
            json!({ "classes": class_count }),
            serde_json::to_value(&computed).unwrap_or(Value::Null),
            selected_value,
            overrides,
            rationale,
        )
        .to_value()
    } else {
        Value::Null
    };
    if auto_enabled {
        hana::utils::io::write_json(&state.root.join(DATASET_AUTO_REL), &auto_value)
            .map_err(ApiError::internal)?;
    }
    Ok(Json(json!({
        "path": DATASET_REL,
        "total_images": manifest.total_images,
        "classes": manifest.classes,
        "per_class": manifest.per_class,
        "image_size": manifest.image_size,
        "seed": manifest.seed,
        "created_at": manifest.created_at,
        "note": manifest.note,
        "manifest_items": manifest.items.len(),
        "auto_config": auto_value,
    })))
}

#[derive(Debug, Deserialize)]
pub struct TrainClassifierRequest {
    /// Workspace-relative dataset folder; defaults to `data/raw/images/shapes`.
    pub data_dir: Option<String>,
    pub epochs: Option<usize>,
    pub image_size: Option<usize>,
    pub hidden_size: Option<usize>,
    pub learning_rate: Option<f64>,
    pub batch_size: Option<usize>,
    pub l2: Option<f64>,
    pub val_fraction: Option<f64>,
    pub seed: Option<u64>,
    pub auto: Option<bool>,
}

/// `POST /api/images/classifier/train` — train and persist the image MLP classifier.
pub async fn train_classifier(
    State(state): State<AppState>,
    Json(payload): Json<TrainClassifierRequest>,
) -> Result<Json<Value>, ApiError> {
    let _guard = ImageJobGuard::acquire(&state)?;
    let default = ImageClassifierConfig::default();
    let data_dir_rel = match payload.data_dir.as_deref() {
        Some(raw) => safe_relative_string(raw, "data_dir")?,
        None => DATASET_REL.to_string(),
    };
    let data_dir = state.root.join(&data_dir_rel);
    if !data_dir.is_dir() {
        return Err(ApiError::new(
            StatusCode::NOT_FOUND,
            format!(
                "Image dataset folder '{data_dir_rel}' was not found; generate the synthetic dataset first"
            ),
        ));
    }
    let hardware = super::auto_tune::hardware_profile();
    let hint = super::auto_tune::ImageDatasetHint::from_dir(&data_dir);
    if hint.classes < 1 || hint.images < 2 {
        return Err(ApiError::bad_request(
            "Image dataset must contain at least one class and two valid images",
        ));
    }
    let (computed, rationale) = super::auto_tune::tune_image_classifier(&hardware, &hint);
    let auto_enabled = payload.auto.unwrap_or(true);
    let image_size = payload.image_size.unwrap_or(if auto_enabled {
        computed.image_size
    } else {
        16
    });
    let config = ImageClassifierConfig {
        epochs: payload
            .epochs
            .unwrap_or(if auto_enabled { computed.epochs } else { 30 }),
        hidden_size: payload.hidden_size.unwrap_or(if auto_enabled {
            computed.hidden_size
        } else {
            default.hidden_size
        }),
        learning_rate: payload.learning_rate.unwrap_or(if auto_enabled {
            computed.learning_rate
        } else {
            default.learning_rate
        }),
        batch_size: payload.batch_size.unwrap_or(if auto_enabled {
            computed.batch_size
        } else {
            default.batch_size
        }),
        l2: payload.l2.unwrap_or(if auto_enabled {
            computed.l2
        } else {
            default.l2
        }),
        seed: payload.seed.unwrap_or(if auto_enabled {
            computed.seed
        } else {
            default.seed
        }),
    };
    let val_fraction = payload.val_fraction.unwrap_or(if auto_enabled {
        computed.val_fraction
    } else {
        0.2
    });
    config.validate().map_err(ApiError::bad_request)?;
    let config_report = config.clone();
    let root = state.root.clone();
    let (checkpoint, report) = tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
        let dataset = load_image_dataset(
            &data_dir,
            image_size,
            ImageLimits::default(),
            val_fraction,
            config.seed,
        )?;
        let (checkpoint, report) = train_image_classifier(&dataset, &config)?;
        checkpoint.save(&root.join(CLASSIFIER_CHECKPOINT_REL))?;
        hana::utils::io::write_json(&root.join(CLASSIFIER_REPORT_REL), &report)?;
        Ok((checkpoint, report))
    })
    .await
    .map_err(|error| ApiError::internal(format!("image classifier task failed: {error}")))?
    .map_err(ApiError::bad_request)?;
    let computed_value = serde_json::to_value(&computed).unwrap_or(Value::Null);
    let selected_value = json!({
        "epochs": config_report.epochs, "image_size": image_size, "hidden_size": config_report.hidden_size,
        "learning_rate": config_report.learning_rate, "batch_size": config_report.batch_size, "l2": config_report.l2,
        "val_fraction": val_fraction, "seed": config_report.seed
    });
    let overrides = if auto_enabled {
        [
            "epochs",
            "image_size",
            "hidden_size",
            "learning_rate",
            "batch_size",
            "l2",
            "val_fraction",
            "seed",
        ]
        .iter()
        .filter(|key| match **key {
            "epochs" => payload.epochs.is_some(),
            "image_size" => payload.image_size.is_some(),
            "hidden_size" => payload.hidden_size.is_some(),
            "learning_rate" => payload.learning_rate.is_some(),
            "batch_size" => payload.batch_size.is_some(),
            "l2" => payload.l2.is_some(),
            "val_fraction" => payload.val_fraction.is_some(),
            "seed" => payload.seed.is_some(),
            _ => false,
        })
        .map(|key| format!("{key}: giá trị gửi lên ghi đè Auto Tune"))
        .collect::<Vec<_>>()
    } else {
        vec!["Auto Tune đã tắt; dùng thông số thủ công/default".to_string()]
    };
    let auto_report = if auto_enabled {
        Some(super::auto_tune::AutoReport::new(
            super::auto_tune::WORKLOAD_IMAGE_CLASSIFIER,
            &hardware,
            hint.to_value(),
            computed_value,
            selected_value,
            overrides,
            rationale,
        ))
    } else {
        None
    };
    let auto_value = auto_report
        .as_ref()
        .map(super::auto_tune::AutoReport::to_value)
        .unwrap_or(Value::Null);
    if auto_enabled {
        hana::utils::io::write_json(&state.root.join(CLASSIFIER_AUTO_REL), &auto_value)
            .map_err(ApiError::internal)?;
    }
    let training_accuracy = report.metadata.train_accuracy;
    Ok(Json(json!({
        "checkpoint": CLASSIFIER_CHECKPOINT_REL,
        "report_path": CLASSIFIER_REPORT_REL,
        "metadata": report.metadata,
        "history": report.history,
        "architecture": report.architecture,
        "dataset": report.dataset,
        "limitations": report.limitations,
        "train_accuracy": training_accuracy,
        "checkpoint_bytes": fs::metadata(state.root.join(CLASSIFIER_CHECKPOINT_REL))
            .map(|meta| meta.len())
            .unwrap_or(0),
        "model_type": checkpoint.model_type,
        "auto_config": auto_value,
    })))
}

#[derive(Debug, Deserialize)]
pub struct PredictRequest {
    /// Workspace-relative image path, e.g. `data/raw/images/shapes/circle/0000.png`.
    pub image: String,
    pub top_k: Option<usize>,
}

/// `POST /api/images/classifier/predict` — classify one image with the saved checkpoint.
pub async fn predict(
    State(state): State<AppState>,
    Json(payload): Json<PredictRequest>,
) -> Result<Json<Value>, ApiError> {
    let checkpoint_path = state.root.join(CLASSIFIER_CHECKPOINT_REL);
    if !checkpoint_path.is_file() {
        return Err(ApiError::new(
            StatusCode::NOT_FOUND,
            "Image classifier checkpoint not found; train the classifier first",
        ));
    }
    let relative = safe_relative_string(&payload.image, "image")?;
    let image_path = state.root.join(&relative);
    if !image_path.is_file() {
        return Err(ApiError::new(
            StatusCode::NOT_FOUND,
            format!("Image file '{relative}' was not found"),
        ));
    }
    let top_k = payload.top_k.unwrap_or(64);
    if top_k == 0 || top_k > 256 {
        return Err(ApiError::bad_request("top_k must be between 1 and 256"));
    }
    let checkpoint =
        ImageClassifierCheckpoint::load(&checkpoint_path).map_err(ApiError::internal)?;
    let mut result = tokio::task::spawn_blocking(move || {
        classify_image(&checkpoint, &image_path, ImageLimits::default())
    })
    .await
    .map_err(|error| ApiError::internal(format!("image prediction task failed: {error}")))?
    .map_err(ApiError::bad_request)?;
    result
        .probabilities
        .sort_by(|a, b| b.probability.total_cmp(&a.probability));
    result.probabilities.truncate(top_k);
    result.path = Some(relative);
    Ok(Json(
        serde_json::to_value(result).map_err(ApiError::internal)?,
    ))
}

#[derive(Debug, Deserialize)]
pub struct TrainVaeRequest {
    pub data_dir: Option<String>,
    pub epochs: Option<usize>,
    pub image_size: Option<usize>,
    pub hidden_size: Option<usize>,
    pub latent_dim: Option<usize>,
    pub learning_rate: Option<f64>,
    pub beta: Option<f64>,
    pub batch_size: Option<usize>,
    pub val_fraction: Option<f64>,
    pub seed: Option<u64>,
    pub auto: Option<bool>,
}

/// `POST /api/images/vae/train` — train and persist the tiny class-conditional VAE.
pub async fn train_generator(
    State(state): State<AppState>,
    Json(payload): Json<TrainVaeRequest>,
) -> Result<Json<Value>, ApiError> {
    let _guard = ImageJobGuard::acquire(&state)?;
    let default = VaeTrainConfig::default();
    let data_dir_rel = match payload.data_dir.as_deref() {
        Some(raw) => safe_relative_string(raw, "data_dir")?,
        None => DATASET_REL.to_string(),
    };
    let data_dir = state.root.join(&data_dir_rel);
    if !data_dir.is_dir() {
        return Err(ApiError::new(
            StatusCode::NOT_FOUND,
            format!(
                "Image dataset folder '{data_dir_rel}' was not found; generate the synthetic dataset first"
            ),
        ));
    }
    let hardware = super::auto_tune::hardware_profile();
    let hint = super::auto_tune::ImageDatasetHint::from_dir(&data_dir);
    if hint.classes < 1 || hint.images < 2 {
        return Err(ApiError::bad_request(
            "Image dataset must contain at least one class and two valid images",
        ));
    }
    let (computed, rationale) = super::auto_tune::tune_image_vae(&hardware, &hint);
    let auto_enabled = payload.auto.unwrap_or(true);
    let image_size = payload.image_size.unwrap_or(if auto_enabled {
        computed.image_size
    } else {
        16
    });
    let config = VaeTrainConfig {
        epochs: payload
            .epochs
            .unwrap_or(if auto_enabled { computed.epochs } else { 25 }),
        hidden_size: payload.hidden_size.unwrap_or(if auto_enabled {
            computed.hidden_size
        } else {
            default.hidden_size
        }),
        latent_dim: payload.latent_dim.unwrap_or(if auto_enabled {
            computed.latent_dim
        } else {
            default.latent_dim
        }),
        learning_rate: payload.learning_rate.unwrap_or(if auto_enabled {
            computed.learning_rate
        } else {
            default.learning_rate
        }),
        beta: payload.beta.unwrap_or(if auto_enabled {
            computed.beta
        } else {
            default.beta
        }),
        batch_size: payload.batch_size.unwrap_or(if auto_enabled {
            computed.batch_size
        } else {
            default.batch_size
        }),
        seed: payload.seed.unwrap_or(if auto_enabled {
            computed.seed
        } else {
            default.seed
        }),
    };
    let val_fraction = payload.val_fraction.unwrap_or(if auto_enabled {
        computed.val_fraction
    } else {
        0.2
    });
    config.validate().map_err(ApiError::bad_request)?;
    let config_report = config.clone();
    let root = state.root.clone();
    let (checkpoint, report) = tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
        let dataset = load_image_dataset(
            &data_dir,
            image_size,
            ImageLimits::default(),
            val_fraction,
            config.seed,
        )?;
        let (checkpoint, report) = train_vae(&dataset, &config)?;
        checkpoint.save(&root.join(VAE_CHECKPOINT_REL))?;
        hana::utils::io::write_json(&root.join(VAE_REPORT_REL), &report)?;
        Ok((checkpoint, report))
    })
    .await
    .map_err(|error| ApiError::internal(format!("image VAE task failed: {error}")))?
    .map_err(ApiError::bad_request)?;
    let computed_value = serde_json::to_value(&computed).unwrap_or(Value::Null);
    let selected_value = json!({
        "epochs": config_report.epochs, "image_size": image_size, "hidden_size": config_report.hidden_size,
        "latent_dim": config_report.latent_dim, "learning_rate": config_report.learning_rate, "beta": config_report.beta,
        "batch_size": config_report.batch_size, "val_fraction": val_fraction, "seed": config_report.seed
    });
    let overrides = if auto_enabled {
        [
            "epochs",
            "image_size",
            "hidden_size",
            "latent_dim",
            "learning_rate",
            "beta",
            "batch_size",
            "val_fraction",
            "seed",
        ]
        .iter()
        .filter(|key| match **key {
            "epochs" => payload.epochs.is_some(),
            "image_size" => payload.image_size.is_some(),
            "hidden_size" => payload.hidden_size.is_some(),
            "latent_dim" => payload.latent_dim.is_some(),
            "learning_rate" => payload.learning_rate.is_some(),
            "beta" => payload.beta.is_some(),
            "batch_size" => payload.batch_size.is_some(),
            "val_fraction" => payload.val_fraction.is_some(),
            "seed" => payload.seed.is_some(),
            _ => false,
        })
        .map(|key| format!("{key}: giá trị gửi lên ghi đè Auto Tune"))
        .collect::<Vec<_>>()
    } else {
        vec!["Auto Tune đã tắt; dùng thông số thủ công/default".to_string()]
    };
    let auto_report = if auto_enabled {
        Some(super::auto_tune::AutoReport::new(
            super::auto_tune::WORKLOAD_IMAGE_VAE,
            &hardware,
            hint.to_value(),
            computed_value,
            selected_value,
            overrides,
            rationale,
        ))
    } else {
        None
    };
    let auto_value = auto_report
        .as_ref()
        .map(super::auto_tune::AutoReport::to_value)
        .unwrap_or(Value::Null);
    if auto_enabled {
        hana::utils::io::write_json(&state.root.join(VAE_AUTO_REL), &auto_value)
            .map_err(ApiError::internal)?;
    }
    Ok(Json(json!({
        "checkpoint": VAE_CHECKPOINT_REL,
        "report_path": VAE_REPORT_REL,
        "metadata": report.metadata,
        "history": report.history,
        "architecture": report.architecture,
        "dataset": report.dataset,
        "limitations": report.limitations,
        "checkpoint_bytes": fs::metadata(state.root.join(VAE_CHECKPOINT_REL))
            .map(|meta| meta.len())
            .unwrap_or(0),
        "model_type": checkpoint.model_type,
        "auto_config": auto_value,
    })))
}

#[derive(Debug, Deserialize)]
pub struct GenerateRequest {
    pub samples_per_class: Option<usize>,
    pub scale: Option<u32>,
    pub seed: Option<u64>,
    pub classes: Option<Vec<String>>,
    pub auto: Option<bool>,
}

/// `POST /api/images/vae/generate` — sample PNGs from the saved VAE checkpoint.
pub async fn generate(
    State(state): State<AppState>,
    Json(payload): Json<GenerateRequest>,
) -> Result<Json<Value>, ApiError> {
    let _guard = ImageJobGuard::acquire(&state)?;
    let checkpoint_path = state.root.join(VAE_CHECKPOINT_REL);
    if !checkpoint_path.is_file() {
        return Err(ApiError::new(
            StatusCode::NOT_FOUND,
            "Image VAE checkpoint not found; train the image VAE first",
        ));
    }
    let default = VaeGenerateConfig::default();
    let classes = match payload.classes {
        Some(classes) => {
            let mut seen = BTreeSet::new();
            let mut cleaned = Vec::with_capacity(classes.len());
            for class in classes {
                let trimmed = class.trim();
                if !seen.insert(trimmed.to_string()) {
                    return Err(ApiError::bad_request(format!(
                        "duplicate class filter '{trimmed}'"
                    )));
                }
                cleaned.push(trimmed.to_string());
            }
            if cleaned.is_empty() {
                None
            } else {
                Some(cleaned)
            }
        }
        None => None,
    };
    let hardware = super::auto_tune::hardware_profile();
    let (computed, rationale) = super::auto_tune::tune_image_generate(&hardware);
    let auto_enabled = payload.auto.unwrap_or(true);
    let samples_per_class = payload.samples_per_class.unwrap_or(if auto_enabled {
        computed.samples_per_class
    } else {
        default.samples_per_class
    });
    let scale = payload.scale.unwrap_or(if auto_enabled {
        computed.scale
    } else {
        default.scale
    });
    let seed = payload.seed.unwrap_or(if auto_enabled {
        computed.seed
    } else {
        default.seed
    });
    let selected_value = json!({ "samples_per_class": samples_per_class, "scale": scale, "seed": seed, "classes": classes });
    let config = VaeGenerateConfig {
        output_dir: state.root.join(GENERATED_REL),
        samples_per_class,
        scale,
        seed,
        classes,
    };
    config.validate().map_err(ApiError::bad_request)?;
    let checkpoint = VaeCheckpoint::load(&checkpoint_path).map_err(ApiError::internal)?;
    let checkpoint_for_task = checkpoint.clone();
    let manifest = tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
        if config.output_dir.is_dir() {
            for entry in fs::read_dir(&config.output_dir)? {
                let path = entry?.path();
                if path.is_file()
                    && path
                        .extension()
                        .and_then(|value| value.to_str())
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("png"))
                {
                    fs::remove_file(&path)?;
                }
            }
        }
        generate_images(&checkpoint_for_task, &checkpoint_path, &config)
    })
    .await
    .map_err(|error| ApiError::internal(format!("image generation task failed: {error}")))?
    .map_err(ApiError::bad_request)?;
    let overrides = if auto_enabled {
        ["samples_per_class", "scale", "seed"]
            .iter()
            .filter(|key| match **key {
                "samples_per_class" => payload.samples_per_class.is_some(),
                "scale" => payload.scale.is_some(),
                "seed" => payload.seed.is_some(),
                _ => false,
            })
            .map(|key| format!("{key}: giá trị gửi lên ghi đè Auto Tune"))
            .collect()
    } else {
        vec!["Auto Tune đã tắt; dùng thông số mặc định/thủ công".to_string()]
    };
    let auto_value = if auto_enabled {
        super::auto_tune::AutoReport::new(
            super::auto_tune::WORKLOAD_IMAGE_GENERATE, &hardware,
            json!({ "class_count": manifest.items.iter().map(|item| item.class.as_str()).collect::<BTreeSet<_>>().len() }),
            serde_json::to_value(&computed).unwrap_or(Value::Null), selected_value, overrides, rationale,
        ).to_value()
    } else {
        Value::Null
    };
    if auto_enabled {
        hana::utils::io::write_json(&state.root.join(GENERATE_AUTO_REL), &auto_value)
            .map_err(ApiError::internal)?;
    }
    let mut response = serde_json::to_value(manifest).map_err(ApiError::internal)?;
    if let Some(object) = response.as_object_mut() {
        object.insert("auto_config".to_string(), auto_value);
    }
    Ok(Json(response))
}

/// `GET /api/images/generated/{file}` — serve one generated PNG from the dedicated folder.
pub async fn generated_file(
    State(state): State<AppState>,
    AxumPath(file): AxumPath<String>,
) -> Result<Response, ApiError> {
    let valid_name = !file.is_empty()
        && file.len() <= 128
        && file.ends_with(".png")
        && file
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' || ch == '.')
        && !file.contains("..");
    if !valid_name {
        return Err(ApiError::bad_request(
            "generated file name must be a plain *.png name",
        ));
    }
    let path = state.root.join(GENERATED_REL).join(&file);
    let bytes = match fs::read(&path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Err(ApiError::new(
                StatusCode::NOT_FOUND,
                format!("Generated image '{file}' was not found"),
            ));
        }
        Err(error) => return Err(ApiError::internal(error)),
    };
    Ok(image_response(Bytes::from(bytes), "image/png", "no-store"))
}

#[derive(Debug, Deserialize)]
pub struct FileQuery {
    pub path: String,
}

/// `GET /api/images/dataset/file?path=...` — preview a dataset image from the default dataset folder.
pub async fn dataset_file(
    State(state): State<AppState>,
    Query(query): Query<FileQuery>,
) -> Result<Response, ApiError> {
    let relative = safe_relative_string(&query.path, "path")?;
    let dataset_root = state.root.join(DATASET_REL);
    let path = dataset_root.join(&relative);
    let Some(content_type) = image_content_type(&path) else {
        return Err(ApiError::bad_request(
            "dataset preview supports only png, jpg, jpeg and bmp files",
        ));
    };
    let bytes = match fs::read(&path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Err(ApiError::new(
                StatusCode::NOT_FOUND,
                format!("Dataset image '{relative}' was not found"),
            ));
        }
        Err(error) => return Err(ApiError::internal(error)),
    };
    if bytes.len() > MAX_DATASET_PREVIEW_BYTES {
        return Err(ApiError::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "Dataset preview image exceeds the 16 MiB preview limit",
        ));
    }
    Ok(image_response(Bytes::from(bytes), content_type, "no-cache"))
}

#[derive(Debug, Deserialize)]
pub struct DatasetUploadQuery {
    pub class: String,
    pub filename: String,
}

/// `POST /api/images/dataset/upload?class=<class>&filename=<name>` — validate and
/// store one uploaded PNG/JPEG/BMP under `<dataset>/<class>/` for later training.
pub async fn upload_dataset_image(
    State(state): State<AppState>,
    Query(query): Query<DatasetUploadQuery>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let _guard = ImageJobGuard::acquire(&state)?;
    let class = validate_dataset_class(&query.class)?;
    let limits = upload_limits();
    let dataset_dir = state.root.join(DATASET_REL);
    let stored = store_image_upload(&dataset_dir.join(&class), &query.filename, &body, limits)?;
    let dataset_relative = format!("{class}/{}", stored.file);
    let workspace_path = format!("{DATASET_REL}/{dataset_relative}");
    let original_filename = query.filename.trim().to_string();
    let uploaded_at = hana::data::versioning::unix_timestamp();
    let entry = json!({
        "class": class,
        "file": stored.file,
        "path": dataset_relative,
        "workspace_path": workspace_path,
        "original_filename": original_filename,
        "sha256": stored.sha256,
        "bytes": body.len(),
        "width": stored.width,
        "height": stored.height,
        "uploaded_at": uploaded_at,
    });
    let uploads_count = record_dataset_upload(&dataset_dir, &entry)?;
    Ok(Json(json!({
        "class": class,
        "file": stored.file,
        "path": entry["path"],
        "workspace_path": entry["workspace_path"],
        "dataset_path": DATASET_REL,
        "original_filename": original_filename,
        "sha256": stored.sha256,
        "bytes": body.len(),
        "width": stored.width,
        "height": stored.height,
        "uploaded_at": uploaded_at,
        "dataset_uploads": uploads_count,
        "note": "Uploaded image decoded and stored under the class folder. Retrain the classifier/VAE to include it; every class needs at least 2 images for a train/validation split.",
    })))
}

#[derive(Debug, Deserialize)]
pub struct PredictUploadQuery {
    pub filename: String,
    pub top_k: Option<usize>,
}

/// `POST /api/images/classifier/predict-upload?filename=<name>&top_k=<k>` — classify
/// one uploaded PNG/JPEG/BMP image with the saved checkpoint.
pub async fn predict_upload(
    State(state): State<AppState>,
    Query(query): Query<PredictUploadQuery>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let checkpoint_path = state.root.join(CLASSIFIER_CHECKPOINT_REL);
    if !checkpoint_path.is_file() {
        return Err(ApiError::new(
            StatusCode::NOT_FOUND,
            "Image classifier checkpoint not found; train the classifier first",
        ));
    }
    let top_k = query.top_k.unwrap_or(64);
    if top_k == 0 || top_k > 256 {
        return Err(ApiError::bad_request("top_k must be between 1 and 256"));
    }
    parse_upload_filename(&query.filename)?;
    let limits = upload_limits();
    let uploads_dir = state.root.join(UPLOADS_REL);
    let stored = store_image_upload(&uploads_dir, &query.filename, &body, limits)?;
    let relative = format!("{UPLOADS_REL}/{}", stored.file);
    let image_path = state.root.join(&relative);
    let checkpoint =
        ImageClassifierCheckpoint::load(&checkpoint_path).map_err(ApiError::internal)?;
    let mut result =
        tokio::task::spawn_blocking(move || classify_image(&checkpoint, &image_path, limits))
            .await
            .map_err(|error| ApiError::internal(format!("image prediction task failed: {error}")))?
            .map_err(ApiError::bad_request)?;
    result
        .probabilities
        .sort_by(|a, b| b.probability.total_cmp(&a.probability));
    result.probabilities.truncate(top_k);
    result.path = Some(relative.clone());
    let mut value = serde_json::to_value(result).map_err(ApiError::internal)?;
    if let Some(object) = value.as_object_mut() {
        object.insert("source_filename".to_string(), json!(query.filename.trim()));
        object.insert("uploaded_path".to_string(), json!(relative));
        object.insert("width".to_string(), json!(stored.width));
        object.insert("height".to_string(), json!(stored.height));
        object.insert("bytes".to_string(), json!(body.len()));
        object.insert("sha256".to_string(), json!(stored.sha256));
    }
    Ok(Json(value))
}

//! Validate raw data, split train/val/test (stratified), scale using train statistics only.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Result};
use ndarray::{Array2, ArrayView2};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde::Serialize;
use sha2::Digest;

use crate::config::{resolve_path, Config};
use crate::data::dataset::{save_split, DatasetSplit, StandardScaler};
use crate::data::formats::{detect_format, load_table, DataFormat};
use crate::data::quality::{
    analyze_table, assess_quality, clean_table, diagnose_table, project_required, table_to_xy,
    DataRepairReport, QualityAssessment, QualityFinding, QualityReport,
};
use crate::data::versioning::{
    compute_version_id, file_sha256, save_manifest, unix_timestamp, DatasetManifest,
};
use crate::utils::io::write_json;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct SplitCounts {
    pub train: usize,
    pub val: usize,
    pub test: usize,
}

#[derive(Debug)]
pub struct PreparedData {
    pub counts: SplitCounts,
    pub processed_dir: PathBuf,
    pub version: String,
    pub manifest: DatasetManifest,
    pub quality: QualityReport,
    pub quality_assessment: QualityAssessment,
    pub repair_report: DataRepairReport,
}

#[derive(Debug, Serialize)]
struct RepairManifest {
    schema_version: u32,
    source_sha256: String,
    cleaned_sha256: String,
    source_records: usize,
    retained_records: usize,
    missing_policy: String,
    outlier_policy: String,
    dropped_source_record_indices: Vec<usize>,
    retained_source_record_indices: Vec<usize>,
    source_to_cleaned_record_mapping: Vec<SourceRecordMapping>,
    applied_repair_mapping: Vec<AppliedRepairMapping>,
    applied_repairs: usize,
    requires_review: usize,
}

#[derive(Debug, Serialize)]
struct SourceRecordMapping {
    source_record_index: usize,
    source_line: Option<usize>,
    source_row_sha256: String,
    cleaned_record_index: Option<usize>,
}

#[derive(Debug, Serialize)]
struct AppliedRepairMapping {
    source_record_index: usize,
    source_line: Option<usize>,
    cleaned_record_index: Option<usize>,
    column: Option<String>,
    issue_code: String,
    action: String,
    source_row_sha256: String,
}

/// Load a raw CSV and reject missing columns, missing/non-numeric/NaN values and invalid labels.
pub fn load_raw_csv(
    path: &Path,
    n_features: usize,
    n_classes: usize,
) -> Result<(Array2<f64>, Vec<usize>)> {
    if n_features == 0 {
        bail!("n_features must be > 0");
    }
    if !path.exists() {
        bail!(
            "Raw data not found: {}. Run `cargo run --release -- make-dataset` first.",
            path.display()
        );
    }
    let table = load_table(path, DataFormat::Csv)?;
    let table = project_required(&table, n_features)?;
    let (rows, y) = table_to_xy(&table, n_features, n_classes)?;
    let flat: Vec<f64> = rows.into_iter().flatten().collect();
    let x = Array2::from_shape_vec((y.len(), n_features), flat)
        .map_err(|error| anyhow!("Failed to build feature matrix: {error}"))?;
    Ok((x, y))
}

/// Return (train, val, test) splits, stratified by class.
pub fn split_dataset(
    x: ArrayView2<'_, f64>,
    y: &[usize],
    val_size: f64,
    test_size: f64,
    seed: u64,
) -> Result<(DatasetSplit, DatasetSplit, DatasetSplit)> {
    if x.nrows() != y.len() {
        bail!("X must have one label per row");
    }
    if !(val_size > 0.0
        && val_size < 1.0
        && test_size > 0.0
        && test_size < 1.0
        && val_size + test_size < 1.0)
    {
        bail!("val_size and test_size must be in (0, 1) and sum to < 1");
    }
    let classes: BTreeSet<usize> = y.iter().copied().collect();
    if classes.len() < 2 {
        bail!("Dataset must contain at least 2 classes");
    }

    let mut rng = StdRng::seed_from_u64(seed);
    let mut train_idx = Vec::new();
    let mut val_idx = Vec::new();
    let mut test_idx = Vec::new();

    for class in classes {
        let mut indices: Vec<usize> = y
            .iter()
            .enumerate()
            .filter_map(|(index, &label)| (label == class).then_some(index))
            .collect();
        indices.shuffle(&mut rng);
        let n_test = (indices.len() as f64 * test_size).round() as usize;
        let n_val = (indices.len() as f64 * val_size).round() as usize;
        if indices.len() < n_test + n_val + 1 {
            bail!(
                "Class {class} has too few samples ({}) for this split",
                indices.len()
            );
        }
        test_idx.extend_from_slice(&indices[..n_test]);
        val_idx.extend_from_slice(&indices[n_test..n_test + n_val]);
        train_idx.extend_from_slice(&indices[n_test + n_val..]);
    }

    train_idx.shuffle(&mut rng);
    val_idx.shuffle(&mut rng);
    test_idx.shuffle(&mut rng);

    let make_split = |indices: &[usize]| -> DatasetSplit {
        let mut split_x = Array2::zeros((indices.len(), x.ncols()));
        let mut split_y = Vec::with_capacity(indices.len());
        for (new_row, &old_row) in indices.iter().enumerate() {
            for col in 0..x.ncols() {
                split_x[[new_row, col]] = x[[old_row, col]];
            }
            split_y.push(y[old_row]);
        }
        DatasetSplit {
            x: split_x,
            y: split_y,
        }
    };

    Ok((
        make_split(&train_idx),
        make_split(&val_idx),
        make_split(&test_idx),
    ))
}

pub fn prepare_data(cfg: &Config, root: &Path) -> Result<PreparedData> {
    let raw_path = resolve_path(root, &cfg.data.raw_path);
    let processed_dir = resolve_path(root, &cfg.data.processed_dir);
    let format = detect_format(&raw_path, cfg.data.format.as_deref())?;
    let raw_hash = file_sha256(&raw_path)?;

    let loaded = load_table(&raw_path, format)?;
    let mut table = project_required(&loaded, cfg.data.n_features)?;
    let original_table = table.clone();
    let n_rows_raw = table.n_rows();

    // Quality report describes the raw input before any cleaning.
    let quality = analyze_table(&table, cfg.data.n_features, cfg.data.n_classes)?;
    write_json(&processed_dir.join("quality_report.json"), &quality)?;
    let mut quality_assessment = assess_quality(&quality);
    let mut repair_report = diagnose_table(
        &table,
        cfg.data.n_features,
        cfg.data.n_classes,
        format == DataFormat::Csv,
        cfg.data.missing,
        cfg.data.outliers,
    );

    if repair_report
        .diagnostics
        .iter()
        .any(|finding| finding.issue_code == "non_finite_value")
    {
        quality_assessment.status = "blocked".into();
        quality_assessment.requires_human_review = true;
        quality_assessment.repair_findings_requires_review = repair_report
            .diagnostics
            .iter()
            .filter(|finding| finding.repair_status == "requires_review")
            .count();
        write_json(
            &processed_dir.join("data_repair_report.json"),
            &repair_report,
        )?;
        write_json(
            &processed_dir.join("quality_assessment.json"),
            &quality_assessment,
        )?;
        bail!("Dataset contains non-finite numeric values; inspect data_repair_report.json and correct the source before training");
    }

    let (dropped_missing_rows, clipped_values) = clean_table(
        &mut table,
        cfg.data.n_features,
        cfg.data.missing,
        cfg.data.outliers,
    )?;
    let cleaned_quality = analyze_table(&table, cfg.data.n_features, cfg.data.n_classes)?;
    if table.n_rows() == 0
        || cleaned_quality.class_counts.len() < 2
        || cleaned_quality.missing_total > 0
    {
        quality_assessment.status = "blocked".into();
        quality_assessment.requires_human_review = true;
        quality_assessment.findings.push(QualityFinding {
            code: "unresolved_data_after_repair".into(),
            severity: "error".into(),
            message: "Sau khi áp dụng policy, dữ liệu vẫn còn missing hoặc không đủ ít nhất hai lớp để huấn luyện.".into(),
            recommended_action: "Kiểm tra lại missing policy và bổ sung dữ liệu/nhãn hợp lệ; Hana không tự tạo hoặc cân bằng lớp.".into(),
            automatic_repair: false,
        });
    }
    let mut retained_source_record_indices = Vec::new();
    let mut dropped_source_record_indices = Vec::new();
    let mut source_to_cleaned_record_mapping = Vec::with_capacity(original_table.n_rows());
    let mut cleaned_record_index = 0usize;
    for (index, row) in original_table.rows.iter().enumerate() {
        let has_missing_feature = row.iter().take(cfg.data.n_features).any(Option::is_none);
        let dropped =
            cfg.data.missing == crate::data::quality::MissingPolicy::Drop && has_missing_feature;
        let row_hash = format!(
            "{:x}",
            sha2::Sha256::digest(serde_json::to_vec(row).unwrap_or_default())
        );
        let source_line = original_table
            .source_lines
            .as_ref()
            .and_then(|lines| lines.get(index).copied());
        if dropped {
            dropped_source_record_indices.push(index + 1);
        } else {
            retained_source_record_indices.push(index + 1);
            cleaned_record_index += 1;
        }
        source_to_cleaned_record_mapping.push(SourceRecordMapping {
            source_record_index: index + 1,
            source_line,
            source_row_sha256: row_hash,
            cleaned_record_index: (!dropped).then_some(cleaned_record_index),
        });
    }
    for finding in &mut repair_report.diagnostics {
        if finding.repair_status != "eligible_by_policy" {
            continue;
        }
        let row = &original_table.rows[finding.record_index - 1];
        let applied = match finding.issue_code.as_str() {
            "missing_value" => {
                if cfg.data.missing == crate::data::quality::MissingPolicy::Drop {
                    finding.column.as_deref() != Some("target")
                        && row.iter().take(cfg.data.n_features).any(Option::is_none)
                } else {
                    finding.column.as_deref() != Some("target")
                        && matches!(
                            cfg.data.missing,
                            crate::data::quality::MissingPolicy::Mean
                                | crate::data::quality::MissingPolicy::Median
                        )
                        && finding
                            .column
                            .as_ref()
                            .and_then(|column| original_table.column_index(column))
                            .is_some_and(|column_index| {
                                original_table.rows.iter().any(|source_row| {
                                    source_row.get(column_index).copied().flatten().is_some()
                                })
                            })
                }
            }
            "iqr_outlier" => {
                if cfg.data.outliers != crate::data::quality::OutlierPolicy::Clip {
                    false
                } else {
                    let source_column = finding
                        .column
                        .as_ref()
                        .and_then(|column| original_table.column_index(column));
                    let cleaned_row = source_to_cleaned_record_mapping
                        .get(finding.record_index.saturating_sub(1))
                        .and_then(|mapping| mapping.cleaned_record_index)
                        .and_then(|index| table.rows.get(index.saturating_sub(1)));
                    match (source_column, cleaned_row) {
                        (Some(column), Some(cleaned_row)) => {
                            row.get(column).copied().flatten()
                                != cleaned_row.get(column).copied().flatten()
                        }
                        _ => false,
                    }
                }
            }
            _ => false,
        };
        finding.repair_status = if applied { "applied" } else { "not_applied" }.into();
    }
    repair_report.applied_count = repair_report
        .diagnostics
        .iter()
        .filter(|finding| finding.repair_status == "applied")
        .count();
    repair_report.review_count = repair_report
        .diagnostics
        .iter()
        .filter(|finding| finding.repair_status == "requires_review")
        .count();
    let applied_repair_mapping = repair_report
        .diagnostics
        .iter()
        .filter(|finding| finding.repair_status == "applied")
        .map(|finding| AppliedRepairMapping {
            source_record_index: finding.record_index,
            source_line: finding.source_line,
            cleaned_record_index: source_to_cleaned_record_mapping
                .get(finding.record_index.saturating_sub(1))
                .and_then(|mapping| mapping.cleaned_record_index),
            column: finding.column.clone(),
            issue_code: finding.issue_code.clone(),
            action: finding.recommended_action.clone(),
            source_row_sha256: finding.source_row_sha256.clone(),
        })
        .collect::<Vec<_>>();
    if repair_report
        .diagnostics
        .iter()
        .any(|finding| finding.severity == "error")
    {
        quality_assessment.status = "blocked".into();
    } else if repair_report.review_count > 0 && quality_assessment.status == "clean" {
        quality_assessment.status = "review_recommended".into();
    }
    if repair_report.review_count > 0 {
        quality_assessment.requires_human_review = true;
    }
    write_json(
        &processed_dir.join("data_repair_report.json"),
        &repair_report,
    )?;
    let cleaned_path = processed_dir.join("cleaned_dataset.csv");
    {
        let mut writer = csv::Writer::from_path(&cleaned_path)?;
        writer.write_record(&table.headers)?;
        for row in &table.rows {
            let cells: Vec<String> = row
                .iter()
                .map(|value| value.map(|v| v.to_string()).unwrap_or_default())
                .collect();
            writer.write_record(cells)?;
        }
        writer.flush()?;
    }
    let repair_manifest = RepairManifest {
        schema_version: 1,
        source_sha256: raw_hash.clone(),
        cleaned_sha256: file_sha256(&cleaned_path)?,
        source_records: n_rows_raw,
        retained_records: table.n_rows(),
        missing_policy: format!("{:?}", cfg.data.missing),
        outlier_policy: format!("{:?}", cfg.data.outliers),
        dropped_source_record_indices,
        retained_source_record_indices,
        source_to_cleaned_record_mapping,
        applied_repair_mapping,
        applied_repairs: repair_report.applied_count,
        requires_review: repair_report.review_count,
    };
    write_json(
        &processed_dir.join("repair_manifest.json"),
        &repair_manifest,
    )?;
    let repair_manifest_sha256 = file_sha256(&processed_dir.join("repair_manifest.json"))?;
    if dropped_missing_rows > 0 {
        quality_assessment.automatic_repairs_performed.push(format!(
            "Đã loại {dropped_missing_rows} dòng thiếu dữ liệu theo chính sách cấu hình."
        ));
    }
    let imputed_features: usize = quality
        .missing_by_column
        .iter()
        .filter(|(column, _)| column.as_str() != "target")
        .filter(|(column, _)| {
            quality
                .features
                .get(*column)
                .is_some_and(|stats| stats.count > 0)
        })
        .map(|(_, count)| *count)
        .sum();
    if imputed_features > 0
        && matches!(
            cfg.data.missing,
            crate::data::quality::MissingPolicy::Mean | crate::data::quality::MissingPolicy::Median
        )
    {
        quality_assessment.automatic_repairs_performed.push(format!(
            "Đã điền {imputed_features} ô feature thiếu theo chính sách {:?}.",
            cfg.data.missing
        ));
    }
    if clipped_values > 0 {
        quality_assessment.automatic_repairs_performed.push(format!(
            "Đã giới hạn {clipped_values} giá trị ngoại lệ theo quy tắc IQR."
        ));
    }
    quality_assessment.repair_findings_applied = repair_report.applied_count;
    quality_assessment.repair_findings_requires_review = repair_report.review_count;
    quality_assessment.repair_manifest_sha256 = Some(repair_manifest_sha256);
    write_json(
        &processed_dir.join("quality_assessment.json"),
        &quality_assessment,
    )?;
    if quality_assessment.status == "blocked" {
        bail!("Prepared dataset is blocked by quality assessment; inspect quality_assessment.json and data_repair_report.json");
    }
    let (rows, y) = table_to_xy(&table, cfg.data.n_features, cfg.data.n_classes)?;
    let n_rows_used = rows.len();
    let flat: Vec<f64> = rows.into_iter().flatten().collect();
    let x = Array2::from_shape_vec((n_rows_used, cfg.data.n_features), flat)
        .map_err(|error| anyhow!("Failed to build feature matrix: {error}"))?;

    let (train, val, test) = split_dataset(
        x.view(),
        &y,
        cfg.data.val_size,
        cfg.data.test_size,
        cfg.seed,
    )?;
    let scaler = StandardScaler::fit(train.x.view())?;
    let counts = SplitCounts {
        train: train.len(),
        val: val.len(),
        test: test.len(),
    };

    let train_x = scaler.transform(train.x.view())?;
    let val_x = scaler.transform(val.x.view())?;
    let test_x = scaler.transform(test.x.view())?;

    save_split(
        &processed_dir.join("train.json"),
        &DatasetSplit {
            x: train_x,
            y: train.y,
        },
        &scaler,
    )?;
    save_split(
        &processed_dir.join("val.json"),
        &DatasetSplit { x: val_x, y: val.y },
        &scaler,
    )?;
    save_split(
        &processed_dir.join("test.json"),
        &DatasetSplit {
            x: test_x,
            y: test.y,
        },
        &scaler,
    )?;

    let version = compute_version_id(
        &raw_hash,
        cfg.data.n_features,
        cfg.data.n_classes,
        cfg.seed,
        cfg.data.val_size,
        cfg.data.test_size,
    );
    let manifest = DatasetManifest {
        version: version.clone(),
        created_at: unix_timestamp(),
        raw_file: cfg.data.raw_path.display().to_string(),
        raw_sha256: raw_hash,
        format,
        n_features: cfg.data.n_features,
        n_classes: cfg.data.n_classes,
        seed: cfg.seed,
        val_size: cfg.data.val_size,
        test_size: cfg.data.test_size,
        n_rows_raw,
        n_rows_used,
        dropped_missing_rows,
        clipped_values,
        train: counts.train,
        val: counts.val,
        test: counts.test,
        features: (0..cfg.data.n_features).map(|i| format!("f{i}")).collect(),
    };
    save_manifest(&processed_dir, &manifest, &scaler)?;

    Ok(PreparedData {
        counts,
        processed_dir,
        version,
        manifest,
        quality,
        quality_assessment,
        repair_report,
    })
}

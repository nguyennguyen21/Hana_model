//! Data quality checks: missing values, class balance, duplicates, constant
//! columns and IQR-based outlier detection for tabular feature data.

use std::collections::BTreeMap;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::data::formats::RawTable;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MissingPolicy {
    /// Fail preprocessing when any required value is missing (default).
    #[default]
    Error,
    /// Remove rows with at least one missing value.
    Drop,
    /// Impute missing feature values with the column mean.
    Mean,
    /// Impute missing feature values with the column median.
    Median,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum OutlierPolicy {
    /// Report outliers in the quality report but keep values untouched (default).
    #[default]
    Keep,
    /// Clip feature values to the IQR fences `[Q1 - 1.5*IQR, Q3 + 1.5*IQR]`.
    Clip,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeatureStats {
    pub count: usize,
    pub mean: f64,
    pub std: f64,
    pub min: f64,
    pub max: f64,
    pub q1: f64,
    pub median: f64,
    pub q3: f64,
    pub lower_fence: f64,
    pub upper_fence: f64,
    pub outliers: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QualityReport {
    pub n_rows: usize,
    pub n_features: usize,
    pub missing_total: usize,
    pub non_finite_total: usize,
    pub missing_by_column: BTreeMap<String, usize>,
    pub duplicate_rows: usize,
    pub features: BTreeMap<String, FeatureStats>,
    pub outlier_total: usize,
    pub class_counts: BTreeMap<String, usize>,
    pub constant_columns: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QualityFinding {
    pub code: String,
    pub severity: String,
    pub message: String,
    pub recommended_action: String,
    pub automatic_repair: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QualityAssessment {
    pub status: String,
    pub findings: Vec<QualityFinding>,
    pub automatic_repairs_performed: Vec<String>,
    pub requires_human_review: bool,
    pub repair_findings_applied: usize,
    pub repair_findings_requires_review: usize,
    pub repair_manifest_sha256: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RowDiagnostic {
    /// One-based data-record index; independent of the header line.
    pub record_index: usize,
    /// Physical CSV line number when the source is CSV (header is line 1).
    pub source_line: Option<usize>,
    pub column: Option<String>,
    pub issue_code: String,
    pub severity: String,
    pub recommended_action: String,
    pub repair_status: String,
    pub source_row_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DataRepairReport {
    pub total_records: usize,
    pub affected_records: usize,
    pub findings_count: usize,
    pub applied_count: usize,
    pub review_count: usize,
    pub diagnostics: Vec<RowDiagnostic>,
}

/// Produce auditable row/cell findings without changing the supplied table.
pub fn diagnose_table(
    table: &RawTable,
    n_features: usize,
    n_classes: usize,
    is_csv: bool,
    missing: MissingPolicy,
    outliers: OutlierPolicy,
) -> DataRepairReport {
    let mut diagnostics = Vec::new();
    let mut duplicate_keys = std::collections::BTreeSet::new();
    let feature_stats: Vec<FeatureStats> = (0..n_features)
        .map(|column| {
            let values: Vec<Option<f64>> = table
                .rows
                .iter()
                .map(|row| row.get(column).copied().flatten())
                .collect();
            feature_stats(&values)
        })
        .collect();

    for (index, row) in table.rows.iter().enumerate() {
        let canonical = serde_json::to_vec(row).unwrap_or_default();
        let row_hash = format!("{:x}", Sha256::digest(&canonical));
        let key: Vec<u64> = row
            .iter()
            .map(|cell| cell.map(f64::to_bits).unwrap_or(u64::MAX))
            .collect();
        let duplicate = !duplicate_keys.insert(key);
        for (column_index, header) in table.headers.iter().enumerate() {
            let value = row.get(column_index).copied().flatten();
            let issue = if value.is_some_and(|v| !v.is_finite()) {
                Some((
                    "non_finite_value",
                    "error",
                    "Thay bằng giá trị hữu hạn đã được xác minh từ nguồn; không tự suy đoán.",
                    "requires_review",
                ))
            } else if value.is_none() {
                Some((
                    "missing_value",
                    if header == "target" {
                        "error"
                    } else {
                        "warning"
                    },
                    if header == "target" {
                        "Bổ sung nhãn thủ công; không được tự suy đoán nhãn."
                    } else {
                        "Chọn chính sách điền feature hoặc loại dòng có kiểm soát."
                    },
                    if header == "target" || missing == MissingPolicy::Error {
                        "requires_review"
                    } else if feature_stats
                        .get(column_index)
                        .is_some_and(|stats| stats.count == 0)
                        && matches!(missing, MissingPolicy::Mean | MissingPolicy::Median)
                    {
                        "requires_review"
                    } else if missing == MissingPolicy::Drop {
                        "eligible_by_policy"
                    } else {
                        "eligible_by_policy"
                    },
                ))
            } else if header == "target"
                && value.is_some_and(|v| v.fract() != 0.0 || v < 0.0 || v >= n_classes as f64)
            {
                Some((
                    "invalid_label",
                    "error",
                    "Kiểm tra và sửa nhãn theo schema; không tự tạo nhãn.",
                    "requires_review",
                ))
            } else if column_index < n_features
                && value.is_some_and(|v| {
                    v < feature_stats[column_index].lower_fence
                        || v > feature_stats[column_index].upper_fence
                })
            {
                Some((
                    "iqr_outlier",
                    "warning",
                    "Đối chiếu nguồn; chỉ clipping khi policy được bật.",
                    if outliers == OutlierPolicy::Clip {
                        "eligible_by_policy"
                    } else {
                        "requires_review"
                    },
                ))
            } else {
                None
            };
            if let Some((code, severity, action, status)) = issue {
                diagnostics.push(RowDiagnostic {
                    record_index: index + 1,
                    source_line: if is_csv {
                        table
                            .source_lines
                            .as_ref()
                            .and_then(|lines| lines.get(index).copied())
                            .or(Some(index + 2))
                    } else {
                        None
                    },
                    column: Some(header.clone()),
                    issue_code: code.into(),
                    severity: severity.into(),
                    recommended_action: action.into(),
                    repair_status: status.into(),
                    source_row_sha256: row_hash.clone(),
                });
            }
        }
        if duplicate {
            diagnostics.push(RowDiagnostic {
                record_index: index + 1,
                source_line: if is_csv {
                    table
                        .source_lines
                        .as_ref()
                        .and_then(|lines| lines.get(index).copied())
                        .or(Some(index + 2))
                } else {
                    None
                },
                column: None,
                issue_code: "possible_duplicate".into(),
                severity: "warning".into(),
                recommended_action: "Đối chiếu nguồn; không tự xóa bản ghi trùng.".into(),
                repair_status: "requires_review".into(),
                source_row_sha256: row_hash,
            });
        }
    }
    let affected_records = diagnostics
        .iter()
        .map(|item| item.record_index)
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    let review_count = diagnostics
        .iter()
        .filter(|item| item.repair_status == "requires_review")
        .count();
    DataRepairReport {
        total_records: table.n_rows(),
        affected_records,
        findings_count: diagnostics.len(),
        applied_count: 0,
        review_count,
        diagnostics,
    }
}

/// Convert descriptive statistics into actionable, non-destructive findings.
/// Duplicate rows and outliers are reported, never silently removed or rewritten.
pub fn assess_quality(report: &QualityReport) -> QualityAssessment {
    let mut findings = Vec::new();
    if report.n_rows == 0 {
        findings.push(QualityFinding {
            code: "empty_dataset".into(),
            severity: "error".into(),
            message: "Dataset không có bản ghi.".into(),
            recommended_action: "Bổ sung dữ liệu hợp lệ trước khi huấn luyện.".into(),
            automatic_repair: false,
        });
    }
    if report.missing_total > 0 {
        findings.push(QualityFinding {
            code: "missing_values".into(), severity: "warning".into(),
            message: format!("Phát hiện {} ô dữ liệu bị thiếu.", report.missing_total),
            recommended_action: "Chọn chính sách drop/mean/median cho feature; nhãn target phải được bổ sung thủ công.".into(),
            automatic_repair: true,
        });
    }
    if report.non_finite_total > 0 {
        findings.push(QualityFinding {
            code: "non_finite_values".into(),
            severity: "error".into(),
            message: format!(
                "Phát hiện {} giá trị NaN hoặc vô cực.",
                report.non_finite_total
            ),
            recommended_action:
                "Kiểm tra và thay bằng giá trị hữu hạn đã được xác minh; không tự impute hoặc clip."
                    .into(),
            automatic_repair: false,
        });
    }
    if report.duplicate_rows > 0 {
        findings.push(QualityFinding {
            code: "duplicate_rows".into(), severity: "warning".into(),
            message: format!("Phát hiện {} dòng trùng hoàn toàn.", report.duplicate_rows),
            recommended_action: "Kiểm tra nguồn dữ liệu; chỉ loại bản ghi trùng sau khi xác nhận chúng không phải quan sát lặp hợp lệ.".into(),
            automatic_repair: false,
        });
    }
    if !report.constant_columns.is_empty() {
        findings.push(QualityFinding {
            code: "constant_features".into(), severity: "warning".into(),
            message: format!("Các feature không biến thiên: {}.", report.constant_columns.join(", ")),
            recommended_action: "Xác minh cột có bị lỗi thu thập; cân nhắc loại feature ở bước chọn đặc trưng, không tự xóa cột nguồn.".into(),
            automatic_repair: false,
        });
    }
    if report.outlier_total > 0 {
        findings.push(QualityFinding {
            code: "outliers_detected".into(), severity: "warning".into(),
            message: format!("Phát hiện {} giá trị ngoại lệ theo quy tắc IQR.", report.outlier_total),
            recommended_action: "Đối chiếu đơn vị và nguồn đo; chỉ clipping khi cấu hình cho phép và lưu lại số lượng đã thay đổi.".into(),
            automatic_repair: true,
        });
    }
    let mut counts: Vec<usize> = report.class_counts.values().copied().collect();
    counts.sort_unstable();
    if counts.len() < 2 {
        findings.push(QualityFinding {
            code: "insufficient_classes".into(),
            severity: "error".into(),
            message: "Dữ liệu không có đủ ít nhất hai lớp hợp lệ.".into(),
            recommended_action: "Bổ sung nhãn thuộc các lớp cần phân loại; không tự tạo nhãn."
                .into(),
            automatic_repair: false,
        });
    } else if counts[0] > 0 && counts[counts.len() - 1] as f64 / counts[0] as f64 >= 10.0 {
        findings.push(QualityFinding {
            code: "severe_class_imbalance".into(), severity: "warning".into(),
            message: "Tỷ lệ lớp lớn nhất/lớp nhỏ nhất đạt ít nhất 10:1.".into(),
            recommended_action: "Xem xét stratified split, metric macro-F1 và bổ sung dữ liệu lớp thiểu số; không nhân bản mẫu tự động.".into(),
            automatic_repair: false,
        });
    }
    let has_error = findings.iter().any(|finding| finding.severity == "error");
    let requires_human_review = findings.iter().any(|finding| !finding.automatic_repair);
    QualityAssessment {
        status: if has_error {
            "blocked"
        } else if findings.is_empty() {
            "clean"
        } else {
            "review_recommended"
        }
        .into(),
        findings,
        automatic_repairs_performed: Vec::new(),
        requires_human_review,
        repair_findings_applied: 0,
        repair_findings_requires_review: 0,
        repair_manifest_sha256: None,
    }
}

/// Keep only `f0..f{n_features-1}` and `target`, preserving row order.
pub fn project_required(table: &RawTable, n_features: usize) -> Result<RawTable> {
    if n_features == 0 {
        bail!("n_features must be > 0");
    }
    let mut required: Vec<String> = (0..n_features).map(|i| format!("f{i}")).collect();
    required.push("target".to_string());
    let mut indices = Vec::with_capacity(required.len());
    let mut missing = Vec::new();
    for column in &required {
        match table.column_index(column) {
            Some(index) => indices.push(index),
            None => missing.push(column.clone()),
        }
    }
    if !missing.is_empty() {
        bail!("Raw data missing columns: {}", missing.join(", "));
    }
    let rows = table
        .rows
        .iter()
        .map(|row| {
            indices
                .iter()
                .map(|&index| row.get(index).copied().flatten())
                .collect()
        })
        .collect();
    Ok(RawTable {
        headers: required,
        rows,
        source_lines: table.source_lines.clone(),
    })
}

/// Validate and convert a projected table (no missing values allowed) into `(x, y)`.
pub fn table_to_xy(
    table: &RawTable,
    n_features: usize,
    n_classes: usize,
) -> Result<(Vec<Vec<f64>>, Vec<usize>)> {
    if n_features == 0 {
        bail!("n_features must be > 0");
    }
    if table.n_rows() == 0 {
        bail!("Raw data has no data rows");
    }
    let mut x = Vec::with_capacity(table.n_rows());
    let mut y = Vec::with_capacity(table.n_rows());
    for (row_index, row) in table.rows.iter().enumerate() {
        let row_number = row_index + 1;
        if row.len() != n_features + 1 {
            bail!("Row {row_number}: expected {} columns", n_features + 1);
        }
        let mut values = Vec::with_capacity(n_features);
        for (col, cell) in row[..n_features].iter().enumerate() {
            let value = cell.ok_or_else(|| {
                anyhow::anyhow!(
                    "Row {row_number}: feature f{col} is missing (use missing: drop/mean/median to handle it)"
                )
            })?;
            if !value.is_finite() {
                bail!("Row {row_number}: feature f{col} is not finite");
            }
            values.push(value);
        }
        let target = row[n_features].ok_or_else(|| {
            anyhow::anyhow!("Row {row_number}: target is missing (cannot impute labels)")
        })?;
        if target.fract() != 0.0 || target < 0.0 || target >= n_classes as f64 {
            bail!("Row {row_number}: target must be an integer in [0, {n_classes})");
        }
        x.push(values);
        y.push(target as usize);
    }
    Ok((x, y))
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let position = q.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    let weight = position - lower as f64;
    sorted[lower] * (1.0 - weight) + sorted[upper] * weight
}

pub fn feature_stats(values: &[Option<f64>]) -> FeatureStats {
    let mut present: Vec<f64> = values
        .iter()
        .filter_map(|value| *value)
        .filter(|value| value.is_finite())
        .collect();
    if present.is_empty() {
        return FeatureStats {
            count: 0,
            mean: 0.0,
            std: 0.0,
            min: 0.0,
            max: 0.0,
            q1: 0.0,
            median: 0.0,
            q3: 0.0,
            lower_fence: 0.0,
            upper_fence: 0.0,
            outliers: 0,
        };
    }
    let count = present.len();
    let mean = present.iter().sum::<f64>() / count as f64;
    let variance = present
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / count as f64;
    present.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let q1 = quantile(&present, 0.25);
    let median = quantile(&present, 0.5);
    let q3 = quantile(&present, 0.75);
    let iqr = q3 - q1;
    let lower_fence = q1 - 1.5 * iqr;
    let upper_fence = q3 + 1.5 * iqr;
    let outliers = present
        .iter()
        .filter(|value| **value < lower_fence || **value > upper_fence)
        .count();
    FeatureStats {
        count,
        mean,
        std: variance.sqrt(),
        min: present[0],
        max: present[count - 1],
        q1,
        median,
        q3,
        lower_fence,
        upper_fence,
        outliers,
    }
}

/// Analyse a projected table (columns `f0..`, `target`) before any repair.
pub fn analyze_table(
    table: &RawTable,
    n_features: usize,
    n_classes: usize,
) -> Result<QualityReport> {
    let mut missing_by_column = BTreeMap::new();
    let mut missing_total = 0usize;
    let mut non_finite_total = 0usize;
    for (col, header) in table.headers.iter().enumerate() {
        let missing = table
            .rows
            .iter()
            .filter(|row| row.get(col).copied().flatten().is_none())
            .count();
        missing_total += missing;
        non_finite_total += table
            .rows
            .iter()
            .filter(|row| {
                row.get(col)
                    .copied()
                    .flatten()
                    .is_some_and(|value| !value.is_finite())
            })
            .count();
        missing_by_column.insert(header.clone(), missing);
    }

    let mut features = BTreeMap::new();
    let mut outlier_total = 0usize;
    let mut constant_columns = Vec::new();
    for col in 0..n_features {
        let name = format!("f{col}");
        let values: Vec<Option<f64>> = table
            .rows
            .iter()
            .map(|row| row.get(col).copied().flatten())
            .collect();
        let stats = feature_stats(&values);
        outlier_total += stats.outliers;
        if stats.count > 1 && stats.min == stats.max {
            constant_columns.push(name.clone());
        }
        features.insert(name, stats);
    }

    let mut class_counts = BTreeMap::new();
    for row in &table.rows {
        if let Some(target) = row.get(n_features).copied().flatten() {
            let label = target as usize;
            if target >= 0.0 && target.fract() == 0.0 && label < n_classes {
                *class_counts.entry(label.to_string()).or_insert(0usize) += 1;
            }
        }
    }

    // Duplicate rows: compare the full projected row (missing-aware via bit pattern).
    let mut seen = std::collections::BTreeSet::new();
    let mut duplicates = 0usize;
    for row in &table.rows {
        let key: Vec<u64> = row
            .iter()
            .map(|cell| cell.map(|value| value.to_bits()).unwrap_or(u64::MAX))
            .collect();
        if !seen.insert(key) {
            duplicates += 1;
        }
    }

    Ok(QualityReport {
        n_rows: table.n_rows(),
        n_features,
        missing_total,
        non_finite_total,
        missing_by_column,
        duplicate_rows: duplicates,
        features,
        outlier_total,
        class_counts,
        constant_columns,
    })
}

fn impute_values(values: &mut [Option<f64>], policy: MissingPolicy) {
    let present: Vec<f64> = values.iter().filter_map(|value| *value).collect();
    if present.is_empty() {
        return;
    }
    let replacement = match policy {
        MissingPolicy::Mean => present.iter().sum::<f64>() / present.len() as f64,
        MissingPolicy::Median => {
            let mut sorted = present.clone();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            quantile(&sorted, 0.5)
        }
        MissingPolicy::Drop | MissingPolicy::Error => return,
    };
    for value in values.iter_mut() {
        if value.is_none() {
            *value = Some(replacement);
        }
    }
}

/// Apply the configured policies. Returns the number of dropped rows and clipped values.
pub fn clean_table(
    table: &mut RawTable,
    n_features: usize,
    missing: MissingPolicy,
    outliers: OutlierPolicy,
) -> Result<(usize, usize)> {
    if let Some((row, column)) = table.rows.iter().enumerate().find_map(|(row_index, row)| {
        row.iter()
            .position(|cell| cell.is_some_and(|value| !value.is_finite()))
            .map(|column_index| (row_index, column_index))
    }) {
        bail!(
            "Record {}: column '{}' contains a non-finite value; manual review is required",
            row + 1,
            table
                .headers
                .get(column)
                .map(String::as_str)
                .unwrap_or("unknown")
        );
    }
    let rows_before = table.n_rows();
    match missing {
        MissingPolicy::Error => {
            if let Some((row, col)) = table
                .rows
                .iter()
                .enumerate()
                .find_map(|(r, row)| row.iter().position(|cell| cell.is_none()).map(|c| (r, c)))
            {
                let column = &table.headers[col];
                bail!(
                    "Row {}: column '{column}' has a missing value (use missing: drop/mean/median to handle it)",
                    row + 1
                );
            }
        }
        MissingPolicy::Drop => {
            if let Some(row) = table
                .rows
                .iter()
                .position(|row| row.get(n_features).copied().flatten().is_none())
            {
                bail!(
                    "Record {}: target is missing (cannot automatically discard or impute labels)",
                    row + 1
                );
            }
            table
                .rows
                .retain(|row| row.iter().take(n_features).all(|cell| cell.is_some()));
        }
        MissingPolicy::Mean | MissingPolicy::Median => {
            // Labels can never be imputed.
            if let Some(row) = table
                .rows
                .iter()
                .position(|row| row.get(n_features).copied().flatten().is_none())
            {
                bail!("Row {}: target is missing (cannot impute labels)", row + 1);
            }
            for col in 0..n_features {
                let mut values: Vec<Option<f64>> = table
                    .rows
                    .iter()
                    .map(|row| row.get(col).copied().flatten())
                    .collect();
                impute_values(&mut values, missing);
                for (row, value) in table.rows.iter_mut().zip(values) {
                    row[col] = value;
                }
            }
        }
    }

    let mut clipped = 0usize;
    if outliers == OutlierPolicy::Clip {
        for col in 0..n_features {
            let values: Vec<Option<f64>> = table
                .rows
                .iter()
                .map(|row| row.get(col).copied().flatten())
                .collect();
            let stats = feature_stats(&values);
            for row in table.rows.iter_mut() {
                if let Some(value) = row[col] {
                    let clamped = value.clamp(stats.lower_fence, stats.upper_fence);
                    if (clamped - value).abs() > 0.0 {
                        clipped += 1;
                    }
                    row[col] = Some(clamped);
                }
            }
        }
    }
    Ok((rows_before - table.n_rows(), clipped))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(rows: Vec<Vec<Option<f64>>>) -> RawTable {
        RawTable {
            headers: vec!["f0".into(), "f1".into(), "target".into()],
            rows,
            source_lines: None,
        }
    }

    #[test]
    fn report_counts_missing_duplicates_classes_and_outliers() {
        let t = table(vec![
            vec![Some(1.0), Some(10.0), Some(0.0)],
            vec![Some(1.0), Some(10.0), Some(0.0)],
            vec![None, Some(12.0), Some(1.0)],
            vec![Some(2.0), Some(11.0), Some(1.0)],
            vec![Some(3.0), Some(10.0), Some(0.0)],
            vec![Some(100.0), Some(11.0), Some(1.0)],
        ]);
        let report = analyze_table(&t, 2, 2).unwrap();
        assert_eq!(report.n_rows, 6);
        assert_eq!(report.missing_total, 1);
        assert_eq!(report.missing_by_column["f0"], 1);
        assert_eq!(report.duplicate_rows, 1);
        assert_eq!(report.class_counts["0"], 3);
        assert_eq!(report.class_counts["1"], 3);
        assert!(report.features["f0"].outliers >= 1);
        assert_eq!(report.features["f1"].outliers, 0);
    }

    #[test]
    fn cleaning_policies_work() {
        // Mean imputation
        let mut t = table(vec![
            vec![Some(1.0), Some(2.0), Some(0.0)],
            vec![None, Some(4.0), Some(1.0)],
            vec![Some(5.0), Some(6.0), Some(0.0)],
        ]);
        clean_table(&mut t, 2, MissingPolicy::Mean, OutlierPolicy::Keep).unwrap();
        assert_eq!(t.rows[1][0], Some(3.0));

        // Median imputation
        let mut t = table(vec![
            vec![Some(1.0), Some(2.0), Some(0.0)],
            vec![None, Some(4.0), Some(1.0)],
            vec![Some(5.0), Some(6.0), Some(0.0)],
            vec![Some(100.0), Some(6.0), Some(0.0)],
        ]);
        clean_table(&mut t, 2, MissingPolicy::Median, OutlierPolicy::Keep).unwrap();
        assert_eq!(t.rows[1][0], Some(5.0));

        // Drop rows
        let mut t = table(vec![
            vec![Some(1.0), Some(2.0), Some(0.0)],
            vec![None, Some(4.0), Some(1.0)],
        ]);
        let (dropped, clipped) =
            clean_table(&mut t, 2, MissingPolicy::Drop, OutlierPolicy::Keep).unwrap();
        assert_eq!(dropped, 1);
        assert_eq!(clipped, 0);
        assert_eq!(t.n_rows(), 1);

        // Error policy rejects
        let mut t = table(vec![vec![None, Some(4.0), Some(1.0)]]);
        assert!(clean_table(&mut t, 2, MissingPolicy::Error, OutlierPolicy::Keep).is_err());

        // Clip outliers
        let mut t = table(vec![
            vec![Some(1.0), Some(0.0), Some(0.0)],
            vec![Some(2.0), Some(0.0), Some(0.0)],
            vec![Some(3.0), Some(0.0), Some(0.0)],
            vec![Some(4.0), Some(0.0), Some(0.0)],
            vec![Some(100.0), Some(0.0), Some(0.0)],
        ]);
        let (_, clipped) =
            clean_table(&mut t, 2, MissingPolicy::Error, OutlierPolicy::Clip).unwrap();
        assert_eq!(clipped, 1);
        assert!(t.rows[4][0].unwrap() < 100.0);
    }

    #[test]
    fn assessment_flags_risks_without_silently_repairing_source_data() {
        let t = table(vec![
            vec![Some(1.0), Some(7.0), Some(0.0)],
            vec![Some(1.0), Some(7.0), Some(0.0)],
            vec![Some(2.0), Some(7.0), Some(0.0)],
            vec![Some(4.0), Some(7.0), Some(1.0)],
            vec![Some(5.0), Some(7.0), Some(1.0)],
            vec![Some(6.0), Some(7.0), Some(1.0)],
            vec![Some(7.0), Some(7.0), Some(1.0)],
            vec![Some(8.0), Some(7.0), Some(1.0)],
            vec![Some(9.0), Some(7.0), Some(1.0)],
            vec![Some(10.0), Some(7.0), Some(1.0)],
            vec![Some(11.0), Some(7.0), Some(1.0)],
            vec![Some(12.0), Some(7.0), Some(1.0)],
            vec![Some(13.0), Some(7.0), Some(1.0)],
            vec![Some(14.0), Some(7.0), Some(1.0)],
            vec![Some(15.0), Some(7.0), Some(1.0)],
            vec![Some(16.0), Some(7.0), Some(1.0)],
            vec![Some(17.0), Some(7.0), Some(1.0)],
            vec![Some(18.0), Some(7.0), Some(1.0)],
            vec![Some(19.0), Some(7.0), Some(1.0)],
            vec![Some(20.0), Some(7.0), Some(1.0)],
            vec![Some(21.0), Some(7.0), Some(1.0)],
            vec![Some(22.0), Some(7.0), Some(1.0)],
            vec![Some(23.0), Some(7.0), Some(1.0)],
            vec![Some(24.0), Some(7.0), Some(1.0)],
            vec![Some(25.0), Some(7.0), Some(1.0)],
            vec![Some(26.0), Some(7.0), Some(1.0)],
            vec![Some(27.0), Some(7.0), Some(1.0)],
            vec![Some(28.0), Some(7.0), Some(1.0)],
            vec![Some(29.0), Some(7.0), Some(1.0)],
            vec![Some(30.0), Some(7.0), Some(1.0)],
            vec![Some(31.0), Some(7.0), Some(1.0)],
            vec![Some(32.0), Some(7.0), Some(1.0)],
            vec![Some(33.0), Some(7.0), Some(1.0)],
            vec![Some(34.0), Some(7.0), Some(1.0)],
            vec![Some(35.0), Some(7.0), Some(1.0)],
            vec![Some(36.0), Some(7.0), Some(1.0)],
            vec![Some(37.0), Some(7.0), Some(1.0)],
            vec![Some(38.0), Some(7.0), Some(1.0)],
            vec![Some(39.0), Some(7.0), Some(1.0)],
            vec![Some(40.0), Some(7.0), Some(1.0)],
        ]);
        let report = analyze_table(&t, 2, 2).unwrap();
        assert_eq!(report.class_counts.get("0"), Some(&3));
        assert_eq!(report.class_counts.get("1"), Some(&37));
        let assessment = assess_quality(&report);
        assert_eq!(assessment.status, "review_recommended");
        assert!(assessment.requires_human_review);
        assert!(assessment
            .findings
            .iter()
            .any(|finding| finding.code == "duplicate_rows" && !finding.automatic_repair));
        assert!(assessment
            .findings
            .iter()
            .any(|finding| finding.code == "constant_features"));
        assert!(assessment
            .findings
            .iter()
            .any(|finding| finding.code == "severe_class_imbalance"));
        assert!(assessment.automatic_repairs_performed.is_empty());
    }

    #[test]
    fn row_diagnostics_keep_csv_header_offset_and_never_repair_labels_or_duplicates() {
        let t = table(vec![
            vec![None, Some(2.0), Some(0.0)],
            vec![Some(1.0), Some(2.0), None],
            vec![Some(1.0), Some(2.0), Some(0.0)],
            vec![Some(1.0), Some(2.0), Some(0.0)],
        ]);
        let report = diagnose_table(&t, 2, 2, true, MissingPolicy::Mean, OutlierPolicy::Keep);
        assert_eq!(report.total_records, 4);
        assert!(report.diagnostics.iter().any(|item| item.record_index == 1
            && item.source_line == Some(2)
            && item.column.as_deref() == Some("f0")
            && item.repair_status == "eligible_by_policy"));
        assert!(report.diagnostics.iter().any(|item| item.record_index == 2
            && item.column.as_deref() == Some("target")
            && item.issue_code == "missing_value"
            && item.repair_status == "requires_review"));
        assert!(report.diagnostics.iter().any(|item| item.record_index == 4
            && item.issue_code == "possible_duplicate"
            && item.repair_status == "requires_review"));
        assert_eq!(
            t.rows[0][0], None,
            "diagnostics must not mutate the source table"
        );

        let all_missing_feature = table(vec![
            vec![None, Some(2.0), Some(0.0)],
            vec![None, Some(3.0), Some(1.0)],
        ]);
        let blocked_repair = diagnose_table(
            &all_missing_feature,
            2,
            2,
            true,
            MissingPolicy::Median,
            OutlierPolicy::Keep,
        );
        assert!(blocked_repair
            .diagnostics
            .iter()
            .filter(|item| item.column.as_deref() == Some("f0"))
            .all(|item| item.repair_status == "requires_review"));

        let mut missing_label = table(vec![vec![Some(1.0), Some(2.0), None]]);
        assert!(clean_table(
            &mut missing_label,
            2,
            MissingPolicy::Drop,
            OutlierPolicy::Keep,
        )
        .is_err());

        let invalid_label = table(vec![vec![Some(1.0), Some(2.0), Some(7.0)]]);
        let invalid_report = diagnose_table(
            &invalid_label,
            2,
            2,
            true,
            MissingPolicy::Mean,
            OutlierPolicy::Clip,
        );
        assert!(invalid_report.diagnostics.iter().any(|finding| {
            finding.issue_code == "invalid_label"
                && finding.column.as_deref() == Some("target")
                && finding.repair_status == "requires_review"
        }));

        let mut duplicates = table(vec![
            vec![Some(1.0), Some(2.0), Some(0.0)],
            vec![Some(1.0), Some(2.0), Some(0.0)],
        ]);
        clean_table(
            &mut duplicates,
            2,
            MissingPolicy::Error,
            OutlierPolicy::Keep,
        )
        .unwrap();
        assert_eq!(
            duplicates.n_rows(),
            2,
            "duplicate observations are never silently deleted"
        );
    }

    #[test]
    fn non_finite_values_are_not_misclassified_as_missing_and_use_csv_source_lines() {
        let t = RawTable {
            headers: vec!["f0".into(), "f1".into(), "target".into()],
            rows: vec![
                vec![Some(f64::NAN), Some(2.0), Some(0.0)],
                vec![Some(f64::INFINITY), Some(3.0), Some(1.0)],
            ],
            source_lines: Some(vec![2, 4]),
        };
        let quality = analyze_table(&t, 2, 2).unwrap();
        assert_eq!(quality.missing_total, 0);
        let diagnostics =
            diagnose_table(&t, 2, 2, true, MissingPolicy::Median, OutlierPolicy::Keep);
        let non_finite = diagnostics
            .diagnostics
            .iter()
            .filter(|finding| finding.issue_code == "non_finite_value")
            .collect::<Vec<_>>();
        assert_eq!(non_finite.len(), 2);
        assert_eq!(non_finite[0].source_line, Some(2));
        assert_eq!(non_finite[1].source_line, Some(4));
        assert!(non_finite
            .iter()
            .all(|finding| finding.repair_status == "requires_review"));
        let mut copy = t.clone();
        assert!(clean_table(&mut copy, 2, MissingPolicy::Median, OutlierPolicy::Keep,).is_err());
    }
}

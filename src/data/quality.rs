//! Data quality checks: missing values, class balance, duplicates, constant
//! columns and IQR-based outlier detection for tabular feature data.

use std::collections::BTreeMap;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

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
    pub missing_by_column: BTreeMap<String, usize>,
    pub duplicate_rows: usize,
    pub features: BTreeMap<String, FeatureStats>,
    pub outlier_total: usize,
    pub class_counts: BTreeMap<String, usize>,
    pub constant_columns: Vec<String>,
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
    let mut present: Vec<f64> = values.iter().filter_map(|value| *value).collect();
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
    for (col, header) in table.headers.iter().enumerate() {
        let missing = table
            .rows
            .iter()
            .filter(|row| row.get(col).copied().flatten().is_none())
            .count();
        missing_total += missing;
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
            table
                .rows
                .retain(|row| row.iter().all(|cell| cell.is_some()));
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

    let rows_before = table.n_rows();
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
        clean_table(&mut t, 2, MissingPolicy::Drop, OutlierPolicy::Keep).unwrap();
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
}

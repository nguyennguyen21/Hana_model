//! Lightweight, deterministic image grouping for unlabeled image collections.
//!
//! This is a CPU-friendly visual baseline (grayscale spatial features + k-means),
//! not a semantic vision encoder. It is useful for rough grouping and review.

use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use super::{decode_grayscale_features, ImageLimits};

const MAX_CLUSTER_IMAGES: usize = 5_000;
const MAX_FEATURE_SIZE: usize = 32;
const MAX_ITERATIONS: usize = 40;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageClusterAssignment {
    pub path: String,
    pub cluster_id: usize,
    pub distance: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageCluster {
    pub cluster_id: usize,
    pub image_count: usize,
    pub representative: String,
    pub members: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageClusteringReport {
    pub algorithm: String,
    pub feature_size: usize,
    pub requested_clusters: usize,
    pub iterations: usize,
    pub image_count: usize,
    pub clusters: Vec<ImageCluster>,
    pub assignments: Vec<ImageClusterAssignment>,
    pub limitation: String,
}

fn squared_distance(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| (a - b) * (a - b)).sum()
}

/// Group images using bounded grayscale spatial features and deterministic k-means.
/// Files are decoded one at a time; only compact feature vectors remain in memory.
pub fn cluster_images(
    paths: &[PathBuf],
    clusters: usize,
    limits: ImageLimits,
    feature_size: usize,
) -> Result<ImageClusteringReport> {
    if paths.is_empty() {
        bail!("No images were supplied for clustering");
    }
    if paths.len() > MAX_CLUSTER_IMAGES {
        bail!("Clustering is limited to {MAX_CLUSTER_IMAGES} images per batch; split the collection into batches");
    }
    if clusters == 0 || clusters > 64 || clusters > paths.len() {
        bail!("clusters must be between 1 and min(image_count, 64)");
    }
    if !(8..=MAX_FEATURE_SIZE).contains(&feature_size) {
        bail!("feature_size must be between 8 and 32");
    }

    let mut ordered = paths.to_vec();
    ordered.sort();
    let mut features = Vec::with_capacity(ordered.len());
    for path in &ordered {
        let row = decode_grayscale_features(path, limits, feature_size).with_context(|| {
            format!("Cannot extract clustering features from {}", path.display())
        })?;
        features.push(row);
    }

    // Farthest-first deterministic seeding avoids random, irreproducible reports.
    let mut centers = vec![features[0].clone()];
    while centers.len() < clusters {
        let next = features
            .iter()
            .max_by(|a, b| {
                let da = centers
                    .iter()
                    .map(|c| squared_distance(a, c))
                    .fold(f64::INFINITY, f64::min);
                let db = centers
                    .iter()
                    .map(|c| squared_distance(b, c))
                    .fold(f64::INFINITY, f64::min);
                da.total_cmp(&db)
            })
            .expect("non-empty features");
        centers.push(next.clone());
    }

    let mut labels = vec![0usize; features.len()];
    let mut iterations = 0;
    for iteration in 0..MAX_ITERATIONS {
        let mut changed = false;
        for (index, feature) in features.iter().enumerate() {
            let best = centers
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    squared_distance(feature, a).total_cmp(&squared_distance(feature, b))
                })
                .map(|(i, _)| i)
                .unwrap_or(0);
            changed |= labels[index] != best;
            labels[index] = best;
        }
        let mut sums = vec![vec![0.0; feature_size * feature_size]; clusters];
        let mut counts = vec![0usize; clusters];
        for (feature, label) in features.iter().zip(&labels) {
            counts[*label] += 1;
            for (sum, value) in sums[*label].iter_mut().zip(feature) {
                *sum += value;
            }
        }
        for index in 0..clusters {
            if counts[index] > 0 {
                for value in &mut sums[index] {
                    *value /= counts[index] as f64;
                }
                centers[index] = sums[index].clone();
            }
        }
        iterations = iteration + 1;
        if !changed {
            break;
        }
    }

    let mut groups = Vec::with_capacity(clusters);
    let mut assignments = Vec::with_capacity(features.len());
    for cluster_id in 0..clusters {
        let indices: Vec<usize> = labels
            .iter()
            .enumerate()
            .filter_map(|(i, label)| (*label == cluster_id).then_some(i))
            .collect();
        let members: Vec<String> = indices
            .iter()
            .map(|i| ordered[*i].to_string_lossy().replace('\\', "/"))
            .collect();
        let representative_index = indices
            .iter()
            .min_by(|a, b| {
                squared_distance(&features[**a], &centers[cluster_id])
                    .total_cmp(&squared_distance(&features[**b], &centers[cluster_id]))
            })
            .copied();
        let representative = representative_index
            .map(|i| ordered[i].to_string_lossy().replace('\\', "/"))
            .unwrap_or_default();
        for index in &indices {
            assignments.push(ImageClusterAssignment {
                path: ordered[*index].to_string_lossy().replace('\\', "/"),
                cluster_id,
                distance: squared_distance(&features[*index], &centers[cluster_id]).sqrt(),
            });
        }
        groups.push(ImageCluster {
            cluster_id,
            image_count: indices.len(),
            representative,
            members,
        });
    }
    assignments.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(ImageClusteringReport {
        algorithm: "grayscale-spatial-features+k-means".into(),
        feature_size,
        requested_clusters: clusters,
        iterations,
        image_count: features.len(),
        clusters: groups,
        assignments,
        limitation: "Lightweight visual grouping only; it is not semantic recognition. Similar colors/layouts may group together even when objects differ. Review groups before assigning training labels.".into(),
    })
}

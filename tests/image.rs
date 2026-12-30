//! End-to-end image lab checks: real PNG fixtures, classifier training,
//! VAE training and PNG sampling with bounded decoding.

use std::fs;
use std::path::Path;

use hana::image::{
    classify_image, decode_grayscale_features, decode_image, generate_images,
    generate_synthetic_images, inspect_images, load_image_dataset, train_image_classifier,
    train_vae, ImageClassifierCheckpoint, ImageClassifierConfig, ImageLimits, SyntheticImageConfig,
    VaeCheckpoint, VaeGenerateConfig, VaeTrainConfig,
};
use tempfile::tempdir;

fn synthetic_dataset(
    root: &Path,
    per_class: usize,
    image_size: usize,
    seed: u64,
) -> std::path::PathBuf {
    let out_dir = root.join("shapes");
    let manifest = generate_synthetic_images(&SyntheticImageConfig {
        out_dir: out_dir.clone(),
        classes: vec!["circle".into(), "square".into(), "cross".into()],
        per_class,
        image_size,
        seed,
    })
    .unwrap();
    assert_eq!(manifest.total_images, per_class * 3);
    out_dir
}

#[test]
fn synthetic_pngs_pass_preflight_and_bounded_decode() {
    let dir = tempdir().unwrap();
    let data = synthetic_dataset(dir.path(), 3, 16, 7);
    let manifest: hana::image::SyntheticImageManifest =
        serde_json::from_str(&fs::read_to_string(data.join("manifest.json")).unwrap()).unwrap();
    let files: Vec<_> = manifest
        .items
        .iter()
        .map(|item| data.join(&item.path))
        .collect();
    let batch = inspect_images(files.clone(), ImageLimits::default(), 100).unwrap();
    assert_eq!(batch.inspected_count, 9);
    assert!(batch.items.iter().all(|item| {
        item.inspection
            .as_ref()
            .is_some_and(|inspection| inspection.status == hana::image::PreflightStatus::Accepted)
    }));

    let decoded = decode_image(&files[0], ImageLimits::default()).unwrap();
    assert_eq!((decoded.width, decoded.height), (16, 16));
    assert_eq!(decoded.rgb.len(), 16 * 16 * 3);

    let features = decode_grayscale_features(&files[0], ImageLimits::default(), 12).unwrap();
    assert_eq!(features.len(), 144);
    assert!(features.iter().all(|value| (0.0..=1.0).contains(value)));

    // Resource limits are enforced before pixel decoding.
    let tiny = ImageLimits {
        max_width: 8,
        max_height: 8,
        ..ImageLimits::default()
    };
    assert!(decode_image(&files[0], tiny).is_err());

    let garbage = dir.path().join("garbage.dat");
    fs::write(&garbage, b"not an image").unwrap();
    assert!(decode_image(&garbage, ImageLimits::default()).is_err());
}

#[test]
fn classifier_learns_synthetic_shapes_without_split_leakage() {
    let dir = tempdir().unwrap();
    let data = synthetic_dataset(dir.path(), 14, 24, 42);
    let dataset = load_image_dataset(&data, 16, ImageLimits::default(), 0.2, 42).unwrap();
    assert_eq!(dataset.classes, vec!["circle", "cross", "square"]);
    assert_eq!(dataset.train_count() + dataset.val_count(), 42);
    assert!(dataset.train_count() > 0 && dataset.val_count() > 0);

    let train_paths: std::collections::BTreeSet<_> = dataset
        .train_records
        .iter()
        .map(|record| record.relative_path.clone())
        .collect();
    let val_paths: std::collections::BTreeSet<_> = dataset
        .val_records
        .iter()
        .map(|record| record.relative_path.clone())
        .collect();
    assert!(train_paths.is_disjoint(&val_paths), "split leaked an image");
    for class_index in 0..dataset.class_count() {
        assert!(dataset.train_y.contains(&class_index));
        assert!(dataset.val_y.contains(&class_index));
    }

    let config = ImageClassifierConfig {
        epochs: 20,
        hidden_size: 24,
        learning_rate: 0.01,
        batch_size: 10,
        l2: 1e-4,
        seed: 7,
        augment: false,
    };
    let (checkpoint, report) = train_image_classifier(&dataset, &config).unwrap();
    assert_eq!(report.history.len(), 20);
    assert!(
        report.history.last().unwrap().val_loss < report.history[0].val_loss,
        "validation loss did not improve: {:?}",
        report.history
    );
    assert!(
        report.metadata.best_val_accuracy >= 0.8,
        "validation accuracy too low: {} history={:?}",
        report.metadata.best_val_accuracy,
        report.history
    );

    let checkpoint_path = dir.path().join("models").join("image_classifier.json");
    checkpoint.save(&checkpoint_path).unwrap();
    let loaded = ImageClassifierCheckpoint::load(&checkpoint_path).unwrap();
    assert_eq!(
        loaded.metadata.best_val_accuracy,
        checkpoint.metadata.best_val_accuracy
    );
    let sample = dataset.val_records.first().unwrap();
    let pixels = decode_grayscale_features(&sample.path, ImageLimits::default(), 16).unwrap();
    let probs_a = checkpoint.model.predict_proba(&pixels).unwrap();
    let probs_b = loaded.model.predict_proba(&pixels).unwrap();
    for (a, b) in probs_a.iter().zip(&probs_b) {
        assert!(
            (a - b).abs() < 1e-12,
            "reloaded weights changed probabilities"
        );
    }

    // Unseen images from a fresh synthetic seed still classify correctly.
    let unseen_dir = dir.path().join("unseen");
    let unseen = generate_synthetic_images(&SyntheticImageConfig {
        out_dir: unseen_dir.clone(),
        classes: vec!["circle".into(), "square".into(), "cross".into()],
        per_class: 1,
        image_size: 24,
        seed: 999,
    })
    .unwrap();
    let mut correct = 0;
    for item in &unseen.items {
        let result = classify_image(
            &loaded,
            &unseen_dir.join(&item.path),
            ImageLimits::default(),
        )
        .unwrap();
        let total: f64 = result
            .probabilities
            .iter()
            .map(|score| score.probability)
            .sum();
        assert!((total - 1.0).abs() < 1e-4, "probabilities must sum to 1");
        if result.predicted_class == item.class {
            correct += 1;
        }
    }
    assert!(
        correct >= 2,
        "expected at least 2/3 unseen shapes classified correctly, got {correct}"
    );
}

#[test]
fn vae_trains_and_generates_deterministic_pngs() {
    let dir = tempdir().unwrap();
    let data = synthetic_dataset(dir.path(), 10, 16, 42);
    let dataset = load_image_dataset(&data, 16, ImageLimits::default(), 0.2, 42).unwrap();
    let config = VaeTrainConfig {
        epochs: 20,
        hidden_size: 32,
        latent_dim: 4,
        learning_rate: 0.01,
        beta: 0.02,
        batch_size: 10,
        seed: 7,
    };
    let (checkpoint, report) = train_vae(&dataset, &config).unwrap();
    assert_eq!(report.history.len(), 20);
    eprintln!(
        "VAE first={:?} best_epoch={} last={:?}",
        report.history.first().unwrap(),
        report.metadata.best_epoch,
        report.history.last().unwrap()
    );
    assert!(
        report.metadata.final_train_loss < report.history[0].train_loss,
        "VAE training loss did not decrease: {:?}",
        report.history
    );
    assert!(
        report.metadata.final_val_mse < 0.12,
        "VAE reconstruction MSE too high: {} history={:?}",
        report.metadata.final_val_mse,
        report.history
    );

    let checkpoint_path = dir.path().join("models").join("image_vae.json");
    checkpoint.save(&checkpoint_path).unwrap();
    let loaded = VaeCheckpoint::load(&checkpoint_path).unwrap();

    // Same latent vector produces class-dependent pixels.
    let z = vec![0.25, -0.5, 0.1, 0.75];
    let circle = loaded.model.decode(&z, 0).unwrap();
    let square = loaded.model.decode(&z, 1).unwrap();
    let difference: f64 = circle
        .iter()
        .zip(&square)
        .map(|(a, b)| (a - b).abs())
        .sum::<f64>()
        / circle.len() as f64;
    assert!(
        difference > 1e-3,
        "class conditioning had no apparent effect: {difference}"
    );

    let out_a = dir.path().join("generated_a");
    let out_b = dir.path().join("generated_b");
    let out_c = dir.path().join("generated_c");
    let gen_config = VaeGenerateConfig {
        output_dir: out_a.clone(),
        samples_per_class: 1,
        scale: 2,
        seed: 123,
        classes: None,
    };
    let manifest_a = generate_images(&loaded, &checkpoint_path, &gen_config).unwrap();
    assert_eq!(manifest_a.items.len(), 3);
    assert_eq!((manifest_a.width, manifest_a.height), (32, 32));
    for item in &manifest_a.items {
        let path = out_a.join(&item.file);
        assert!(path.is_file());
        let inspected = inspect_images([&path], ImageLimits::default(), 1).unwrap();
        assert_eq!(
            inspected.items[0].inspection.as_ref().unwrap().status,
            hana::image::PreflightStatus::Accepted
        );
        assert!(item.mean_intensity > 0.0 && item.mean_intensity < 1.0);
    }
    let hashes: std::collections::BTreeSet<_> = manifest_a
        .items
        .iter()
        .map(|item| item.sha256.clone())
        .collect();
    assert_eq!(
        hashes.len(),
        3,
        "samples should differ across classes/seeds"
    );

    let mut gen_b = gen_config.clone();
    gen_b.output_dir = out_b.clone();
    let manifest_b = generate_images(&loaded, &checkpoint_path, &gen_b).unwrap();
    let hashes_b: Vec<_> = manifest_b.items.iter().map(|item| &item.sha256).collect();
    let hashes_a: Vec<_> = manifest_a.items.iter().map(|item| &item.sha256).collect();
    assert_eq!(
        hashes_a, hashes_b,
        "generation with the same seed must be reproducible"
    );

    let mut gen_c = gen_b.clone();
    gen_c.output_dir = out_c.clone();
    gen_c.seed = 124;
    let manifest_c = generate_images(&loaded, &checkpoint_path, &gen_c).unwrap();
    assert_ne!(hashes_a[0].as_str(), manifest_c.items[0].sha256.as_str());
    assert!(out_a.join("manifest.json").is_file());
}

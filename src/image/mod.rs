//! Hana image lab: safe image intake preflight, bounded decoding, PNG
//! classification and a tiny from-scratch class-conditional VAE generator.
//!
//! Scope is intentionally honest: this module never downloads pretrained
//! vision weights and does not claim photo-realistic generation. The preflight
//! checks signatures/dimensions; `decode` adds bounded PNG/JPEG/BMP pixel
//! decoding; classifier training preserves RGB while the small VAE remains grayscale.

mod classifier;
mod clustering;
mod dataset;
mod decode;
mod generate;
mod inspect;
mod optim;
mod synthetic;
mod vae;

pub use classifier::{
    classify_image, classify_pixels, train_image_classifier, ClassScore, ImageClassification,
    ImageClassifier, ImageClassifierCheckpoint, ImageClassifierConfig, ImageClassifierMetadata,
    ImageEpochMetrics, ImageTrainingReport,
};
pub use clustering::{cluster_images, ImageCluster, ImageClusterAssignment, ImageClusteringReport};
pub use dataset::{
    discover_image_classes, load_image_dataset, load_image_dataset_rgb, ImageDataset, ImageRecord,
};
pub use decode::{decode_grayscale_features, decode_image, decode_rgb_features, DecodedImage};
pub use generate::{
    generate_images, save_grayscale_png, GeneratedImageFile, GenerationManifest, SavedPng,
    VaeGenerateConfig,
};
pub use inspect::{
    inspect_image, inspect_images, ImageBatchInspection, ImageFileResult, ImageFormat,
    ImageInspection, ImageLimits, PreflightStatus,
};
pub use synthetic::{
    generate_synthetic_images, SyntheticImageConfig, SyntheticImageEntry, SyntheticImageManifest,
    SYNTHETIC_CLASSES,
};
pub use vae::{
    train_vae, Vae, VaeCheckpoint, VaeEpochMetrics, VaeMetadata, VaeTrainConfig, VaeTrainingReport,
};

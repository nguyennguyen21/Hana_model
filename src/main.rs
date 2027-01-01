use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;

use hana::config::{resolve_config, resolve_path};
use hana::data::make_dataset::make_dataset;
use hana::data::preprocess::prepare_data;
use hana::data::versioning::list_versions;
use hana::evaluation::compare::compare_checkpoints;
use hana::evaluation::cross_validation::run_cross_validation;
use hana::evaluation::evaluate::run_evaluate;
use hana::image::{
    classify_image, generate_images, generate_synthetic_images, inspect_images, load_image_dataset,
    train_image_classifier, train_vae, ImageClassifierCheckpoint, ImageClassifierConfig,
    ImageLimits, SyntheticImageConfig, VaeCheckpoint, VaeGenerateConfig, VaeTrainConfig,
};
use hana::inference::predict::{
    parse_feature_row, predict_batched, predict_single, read_features_csv, write_predictions,
};
use hana::language::{
    evaluate_transformer_instruction_model, fine_tune_transformer_instruction_model_with_split,
    read_instruction_jsonl, read_instruction_jsonl_partition, DEFAULT_VALIDATION_FRACTION,
    resume_transformer_instruction_model_with_split, resume_transformer_language_model_with_split,
    train_language_model, train_transformer_instruction_model, train_transformer_language_model,
    train_transformer_language_model_with_split, LanguageCheckpoint, LanguageTrainConfig,
    TransformerCheckpoint, TransformerConfig, TransformerDecoderLanguageModel,
    TransformerTrainConfig,
};
use hana::models::checkpoint::Checkpoint;
use hana::models::registry::ModelRegistry;
use hana::training::train::train_model;
use hana::training::tuning::{load_grid, run_tuning};
use hana::utils::io::write_json;

#[derive(Parser)]
#[command(
    name = "hana",
    version,
    about = "Khung du an xay dung mo hinh AI tu con so 0"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Generate a synthetic raw CSV dataset
    MakeDataset {
        #[arg(long, default_value = "configs/train.json")]
        config: PathBuf,
    },
    /// Validate, clean, split and scale raw data into processed JSON splits
    Preprocess {
        #[arg(long, default_value = "configs/train.json")]
        config: PathBuf,
    },
    /// Train the model configured in `model.kind`
    Train {
        #[arg(long, default_value = "configs/train.json")]
        config: PathBuf,
    },
    /// Evaluate a checkpoint on a processed split
    Evaluate {
        #[arg(long, default_value = "models/checkpoints/best.json")]
        checkpoint: PathBuf,
        #[arg(long, default_value = "data/processed/test.json")]
        split: PathBuf,
        #[arg(long, default_value = "reports/metrics/test_metrics.json")]
        out: PathBuf,
    },
    /// Predict labels for rows of a feature CSV (or a single row)
    Predict {
        #[arg(long, default_value = "models/checkpoints/best.json")]
        checkpoint: PathBuf,
        /// Input CSV with f0..fN columns (not needed with --single)
        #[arg(long)]
        input: Option<PathBuf>,
        /// Predict one sample from comma-separated raw feature values
        #[arg(long)]
        single: Option<String>,
        /// Number of rows to print; 0 means all
        #[arg(long, default_value_t = 10)]
        limit: usize,
        /// Batch size for chunked inference
        #[arg(long, default_value_t = 1024)]
        batch_size: usize,
        /// Write predictions to JSON or CSV instead of/alongside stdout
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// List recorded dataset versions
    Versions {
        #[arg(long, default_value = "data/processed")]
        processed_dir: PathBuf,
    },
    /// Inspect image signatures, dimensions, resource limits and SHA-256 without decoding pixels
    InspectImages {
        /// Image files to inspect
        #[arg(required = true)]
        paths: Vec<PathBuf>,
        /// Maximum number of files to open; remaining inputs are counted as skipped
        #[arg(long, default_value_t = 100)]
        max_files: usize,
        /// Optional JSON report output path
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Generate a deterministic synthetic PNG image dataset (class folders)
    ImageMakeDataset {
        /// Output folder written as `<out>/<class>/<index>.png` plus `manifest.json`
        #[arg(long, default_value = "data/raw/images/shapes")]
        out: PathBuf,
        /// Comma-separated shape classes (supported: circle, square, cross)
        #[arg(long, value_delimiter = ',', default_value = "circle,square,cross")]
        classes: Vec<String>,
        #[arg(long, default_value_t = 40)]
        per_class: usize,
        #[arg(long, default_value_t = 32)]
        image_size: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Train the from-scratch pixel MLP image classifier on a class-folder image dataset
    ImageTrain {
        /// Dataset folder with `<class>/<image>.png|jpg|jpeg|bmp`
        #[arg(long, default_value = "data/raw/images/shapes")]
        data_dir: PathBuf,
        #[arg(long, default_value = "models/image/shapes-classifier.json")]
        checkpoint: PathBuf,
        #[arg(long, default_value = "reports/images/shapes-classifier.json")]
        report: PathBuf,
        #[arg(long, default_value_t = 30)]
        epochs: usize,
        /// Downsampled grayscale size used as classifier input (8..64)
        #[arg(long, default_value_t = 16)]
        image_size: usize,
        #[arg(long, default_value_t = 32)]
        hidden_size: usize,
        #[arg(long, default_value_t = 0.01)]
        learning_rate: f64,
        #[arg(long, default_value_t = 16)]
        batch_size: usize,
        #[arg(long, default_value_t = 0.0001)]
        l2: f64,
        /// Fraction of each class held out for validation (0, 0.5]
        #[arg(long, default_value_t = 0.2)]
        val_fraction: f64,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Random horizontal flip + brightness jitter on training samples
        #[arg(long, default_value_t = false)]
        augment: bool,
    },
    /// Classify one image file with a saved Hana image classifier checkpoint
    ImagePredict {
        #[arg(long, default_value = "models/image/shapes-classifier.json")]
        checkpoint: PathBuf,
        #[arg(long)]
        image: PathBuf,
        /// Show only the top K class probabilities
        #[arg(long, default_value_t = 3)]
        top_k: usize,
    },
    /// Train the from-scratch class-conditional VAE image generator on an image folder
    ImageVaeTrain {
        #[arg(long, default_value = "data/raw/images/shapes")]
        data_dir: PathBuf,
        #[arg(long, default_value = "models/image/shapes-vae.json")]
        checkpoint: PathBuf,
        #[arg(long, default_value = "reports/images/shapes-vae.json")]
        report: PathBuf,
        #[arg(long, default_value_t = 25)]
        epochs: usize,
        /// Downsampled grayscale size used by the VAE (8..64)
        #[arg(long, default_value_t = 16)]
        image_size: usize,
        #[arg(long, default_value_t = 48)]
        hidden_size: usize,
        #[arg(long, default_value_t = 6)]
        latent_dim: usize,
        #[arg(long, default_value_t = 0.01)]
        learning_rate: f64,
        #[arg(long, default_value_t = 0.02)]
        beta: f64,
        #[arg(long, default_value_t = 16)]
        batch_size: usize,
        /// Fraction of each class held out for validation (0, 0.5]
        #[arg(long, default_value_t = 0.2)]
        val_fraction: f64,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Sample PNGs from a trained Hana VAE checkpoint
    ImageGenerate {
        #[arg(long, default_value = "models/image/shapes-vae.json")]
        checkpoint: PathBuf,
        #[arg(long, default_value = "reports/images/generated")]
        out_dir: PathBuf,
        /// Number of samples generated per selected class
        #[arg(long, default_value_t = 2)]
        samples_per_class: usize,
        /// Nearest-neighbor upscale factor for saved PNGs (1..8)
        #[arg(long, default_value_t = 4)]
        scale: u32,
        /// Optional comma-separated class subset; default is every class in the checkpoint
        #[arg(long, value_delimiter = ',')]
        classes: Vec<String>,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Grid-search hyperparameters on the validation split
    Tune {
        #[arg(long, default_value = "configs/train.json")]
        config: PathBuf,
        #[arg(long, default_value = "configs/tune.json")]
        grid: PathBuf,
        #[arg(long, default_value = "reports/metrics/tuning.json")]
        out: PathBuf,
        /// Optional path for the best checkpoint
        #[arg(long)]
        save_best: Option<PathBuf>,
    },
    /// Stratified k-fold cross-validation on the raw data
    Cv {
        #[arg(long, default_value = "configs/train.json")]
        config: PathBuf,
        #[arg(long, default_value_t = 5)]
        folds: usize,
        #[arg(long, default_value = "reports/metrics/cv.json")]
        out: PathBuf,
    },
    /// Compare checkpoints on the same processed split
    Compare {
        #[arg(long, value_delimiter = ',', required = true)]
        checkpoints: Vec<PathBuf>,
        #[arg(long, default_value = "data/processed/test.json")]
        split: PathBuf,
        #[arg(long, default_value = "reports/metrics/compare.json")]
        out: PathBuf,
    },
    /// Register a checkpoint in the model registry
    Register {
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long)]
        name: String,
        #[arg(long, default_value = "models/registry")]
        registry_dir: PathBuf,
    },
    /// List registered models and versions
    Models {
        #[arg(long, default_value = "models/registry")]
        registry_dir: PathBuf,
    },
    /// Activate a specific model version (optionally copying it to the served checkpoint path)
    Activate {
        #[arg(long)]
        name: String,
        #[arg(long)]
        version: u32,
        #[arg(long, default_value = "models/registry")]
        registry_dir: PathBuf,
        #[arg(long)]
        checkpoint_out: Option<PathBuf>,
    },
    /// Roll back a registered model to its previous version
    Rollback {
        #[arg(long)]
        name: String,
        #[arg(long, default_value = "models/registry")]
        registry_dir: PathBuf,
        #[arg(long)]
        checkpoint_out: Option<PathBuf>,
    },
    /// Train Hana's from-scratch neural next-token language baseline on a UTF-8 text corpus
    TrainText {
        #[arg(long)]
        input: PathBuf,
        #[arg(long, default_value = "models/language/first_model.json")]
        checkpoint: PathBuf,
        #[arg(long, default_value = "reports/language/train_metrics.json")]
        report: PathBuf,
        #[arg(long, default_value_t = 30)]
        epochs: usize,
        #[arg(long, default_value_t = 0.05)]
        learning_rate: f64,
        #[arg(long, default_value_t = 32)]
        hidden_size: usize,
        #[arg(long, default_value_t = 4000)]
        max_vocab: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Generate a short continuation using a Hana language checkpoint trained from scratch
    GenerateText {
        #[arg(long, default_value = "models/language/first_model.json")]
        checkpoint: PathBuf,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 30)]
        max_new_tokens: usize,
        #[arg(long, default_value_t = 0.8)]
        temperature: f64,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Train Hana's decoder-only causal Transformer from random initialization
    TrainTransformerText {
        #[arg(long)]
        input: PathBuf,
        /// Optional explicit validation document file; enables exact checkpoint resume later
        #[arg(long)]
        validation_input: Option<PathBuf>,
        #[arg(long, default_value = "models/language/transformer/first_model.json")]
        checkpoint: PathBuf,
        #[arg(
            long,
            default_value = "reports/language/transformer/train_metrics.json"
        )]
        report: PathBuf,
        #[arg(long, default_value_t = 10)]
        epochs: usize,
        #[arg(long, default_value_t = 0.001)]
        learning_rate: f64,
        #[arg(long, default_value_t = 32)]
        d_model: usize,
        #[arg(long, default_value_t = 4)]
        n_heads: usize,
        /// Number of independently parameterized causal decoder blocks (1..8)
        #[arg(long, default_value_t = 1)]
        n_layers: usize,
        #[arg(long, default_value_t = 64)]
        max_seq_len: usize,
        #[arg(long, default_value_t = 128)]
        ff_hidden_size: usize,
        #[arg(long, default_value_t = 4000)]
        max_vocab: usize,
        /// Number of next-token examples accumulated before each AdamW update (1..1024)
        #[arg(long, default_value_t = 1)]
        batch_size: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Use rotary position embeddings (RoPE) instead of learned absolute positions only
        #[arg(long, default_value_t = false)]
        use_rope: bool,
    },
    /// Resume a saved next-token Transformer using its original train/validation document split
    ResumeTransformerText {
        /// Exact same training documents used by the original run
        #[arg(long)]
        train_input: PathBuf,
        /// Exact same validation documents used by the original run
        #[arg(long)]
        validation_input: PathBuf,
        #[arg(long, default_value = "models/language/transformer/first_model.json")]
        checkpoint: PathBuf,
        #[arg(
            long,
            default_value = "reports/language/transformer/resume_metrics.json"
        )]
        report: PathBuf,
        #[arg(long, default_value_t = 1)]
        additional_epochs: usize,
        /// Override the checkpoint learning rate; defaults to the saved value
        #[arg(long)]
        learning_rate: Option<f64>,
        /// Override the saved mini-batch size; defaults to the saved value
        #[arg(long)]
        batch_size: Option<usize>,
    },
    /// Resume a from-scratch assistant-only SFT checkpoint using its exact original split
    ResumeTransformerChat {
        /// JSONL records used for the original SFT training partition
        #[arg(long)]
        train_input: PathBuf,
        /// JSONL records used for the original SFT validation partition
        #[arg(long)]
        validation_input: PathBuf,
        #[arg(long, default_value = "models/language/chat/first_model.json")]
        checkpoint: PathBuf,
        /// New checkpoint path; existing files are never overwritten
        #[arg(long, default_value = "models/language/chat/resumed_model.json")]
        output_checkpoint: PathBuf,
        #[arg(long, default_value = "reports/language/chat/resume_metrics.json")]
        report: PathBuf,
        #[arg(long, default_value_t = 1)]
        additional_epochs: usize,
        /// Override the checkpoint learning rate; defaults to the saved value
        #[arg(long)]
        learning_rate: Option<f64>,
        /// Override the saved mini-batch size; defaults to the saved value
        #[arg(long)]
        batch_size: Option<usize>,
    },
    /// Generate text with a saved Hana Transformer checkpoint
    GenerateTransformerText {
        #[arg(long, default_value = "models/language/transformer/first_model.json")]
        checkpoint: PathBuf,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 30)]
        max_new_tokens: usize,
        #[arg(long, default_value_t = 0.8)]
        temperature: f64,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Evaluate assistant-response loss of a saved SFT checkpoint on held-out JSONL records (no updates)
    EvaluateTransformerChat {
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long)]
        input: PathBuf,
    },
    /// Convert a Transformer checkpoint between JSON and safetensors formats
    ConvertCheckpoint {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
    /// Fine-tune a pretrained Hana Transformer checkpoint on JSONL instruction/response pairs
    FinetuneTransformerChat {
        /// Pretrained next-token checkpoint (JSON or safetensors)
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long)]
        input: PathBuf,
        #[arg(long, default_value = "models/language/chat/finetuned_model.json")]
        output_checkpoint: PathBuf,
        #[arg(long, default_value = "reports/language/chat/finetune_metrics.json")]
        report: PathBuf,
        #[arg(long, default_value_t = 8)]
        epochs: usize,
        #[arg(long, default_value_t = 0.001)]
        learning_rate: f64,
        #[arg(long, default_value_t = 4)]
        batch_size: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Stop after this many epochs without validation-loss improvement (0 = disabled)
        #[arg(long, default_value_t = 6)]
        early_stopping_patience: usize,
        /// Return the best-validation-loss epoch snapshot instead of the final epoch
        #[arg(long, default_value_t = true)]
        select_best_validation_checkpoint: bool,
    },
    /// Fine-tune Hana's from-scratch Transformer on JSONL instruction/response pairs (assistant-only loss)
    TrainTransformerChat {
        #[arg(long)]
        input: PathBuf,
        #[arg(long, default_value = "models/language/chat/first_model.json")]
        checkpoint: PathBuf,
        #[arg(long, default_value = "reports/language/chat/train_metrics.json")]
        report: PathBuf,
        #[arg(long, default_value_t = 10)]
        epochs: usize,
        #[arg(long, default_value_t = 0.001)]
        learning_rate: f64,
        #[arg(long, default_value_t = 32)]
        d_model: usize,
        #[arg(long, default_value_t = 4)]
        n_heads: usize,
        #[arg(long, default_value_t = 2)]
        n_layers: usize,
        #[arg(long, default_value_t = 128)]
        max_seq_len: usize,
        #[arg(long, default_value_t = 128)]
        ff_hidden_size: usize,
        #[arg(long, default_value_t = 4000)]
        max_vocab: usize,
        /// Number of assistant-response examples accumulated before each AdamW update (1..1024)
        #[arg(long, default_value_t = 1)]
        batch_size: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Stop after this many epochs without validation-loss improvement (0 = disabled)
        #[arg(long, default_value_t = 6)]
        early_stopping_patience: usize,
        /// Return the best-validation-loss epoch snapshot instead of the final epoch
        #[arg(long, default_value_t = true)]
        select_best_validation_checkpoint: bool,
        /// Use rotary position embeddings (RoPE) instead of learned absolute positions only
        #[arg(long, default_value_t = false)]
        use_rope: bool,
    },
}

fn publish_checkpoint(
    registry: &ModelRegistry,
    name: &str,
    version: u32,
    out: Option<&Path>,
) -> Result<()> {
    if let Some(out) = out {
        let source = registry.resolve(name, Some(version))?;
        if let Some(parent) = out.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::copy(&source, out)
            .with_context(|| format!("Failed to copy {} to {}", source.display(), out.display()))?;
    }
    Ok(())
}

fn read_text_documents(input: &Path) -> Result<Vec<String>> {
    let text = fs::read_to_string(input)
        .with_context(|| format!("Cannot read UTF-8 text corpus {}", input.display()))?;
    let mut documents = Vec::new();
    let mut current_document = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            if !current_document.is_empty() {
                documents.push(current_document.join(" "));
                current_document.clear();
            }
        } else {
            current_document.push(line);
        }
    }
    if !current_document.is_empty() {
        documents.push(current_document.join(" "));
    }
    Ok(documents)
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::MakeDataset { config } => {
            let (cfg, root) = resolve_config(&config)?;
            let raw_path = make_dataset(&cfg, &root)?;
            println!(
                "Wrote {} rows x {} features -> {}",
                cfg.data.n_samples,
                cfg.data.n_features,
                raw_path.display()
            );
        }
        Command::Preprocess { config } => {
            let (cfg, root) = resolve_config(&config)?;
            let prepared = prepare_data(&cfg, &root)?;
            println!(
                "Prepared splits: train={} val={} test={} version={} -> {}",
                prepared.counts.train,
                prepared.counts.val,
                prepared.counts.test,
                prepared.version,
                prepared.processed_dir.display()
            );
            println!(
                "Quality: rows={} missing={} duplicates={} outliers={} -> {}",
                prepared.quality.n_rows,
                prepared.quality.missing_total,
                prepared.quality.duplicate_rows,
                prepared.quality.outlier_total,
                prepared.processed_dir.join("quality_report.json").display()
            );
        }
        Command::Train { config } => {
            let (cfg, root) = resolve_config(&config)?;
            let output = train_model(&cfg, &root)?;
            let metadata = &output.report.metadata;
            println!(
                "Model {} | best epoch {}/{}: val_loss={} val_accuracy={:.4}",
                output.report.model_type,
                metadata.best_epoch,
                output.report.epochs_run,
                metadata.val_loss,
                metadata.val_accuracy
            );
            println!("Checkpoint: {}", output.checkpoint_path.display());
            println!(
                "Train metrics: {}",
                resolve_path(&root, &cfg.output.train_metrics).display()
            );
        }
        Command::Evaluate {
            checkpoint,
            split,
            out,
        } => {
            let report = run_evaluate(&checkpoint, &split, &out)?;
            println!(
                "Test n={} loss={} accuracy={:.4} roc_auc={:?} pr_auc={:?} -> {}",
                report.n_samples,
                report.loss,
                report.accuracy,
                report.roc_auc_macro,
                report.pr_auc_macro,
                out.display()
            );
        }
        Command::Predict {
            checkpoint,
            input,
            single,
            limit,
            batch_size,
            out,
        } => {
            let checkpoint = Checkpoint::load(&checkpoint)?;
            if let Some(text) = single {
                let features = parse_feature_row(&text)?;
                let prediction = predict_single(&checkpoint, &features)?;
                if let Some(out) = &out {
                    write_predictions(out, std::slice::from_ref(&prediction))?;
                }
                println!("{}", serde_json::to_string_pretty(&prediction)?);
            } else {
                let input = input.context("Provide --input <csv> or --single <features>")?;
                let x = read_features_csv(&input, checkpoint.model.n_features())?;
                let limit = if limit == 0 { None } else { Some(limit) };
                let predictions = predict_batched(&checkpoint, x.view(), batch_size, limit)?;
                if let Some(out) = &out {
                    write_predictions(out, &predictions)?;
                    println!(
                        "Wrote {} predictions -> {}",
                        predictions.len(),
                        out.display()
                    );
                } else {
                    println!("{}", serde_json::to_string_pretty(&predictions)?);
                }
            }
        }
        Command::Versions { processed_dir } => {
            let versions = list_versions(&processed_dir)?;
            if versions.is_empty() {
                println!("No dataset versions found in {}", processed_dir.display());
            }
            for manifest in versions {
                println!(
                    "{} | {:?} | rows raw={} used={} | splits {}/{}/{} | seed={} | created_at={}",
                    manifest.version,
                    manifest.format,
                    manifest.n_rows_raw,
                    manifest.n_rows_used,
                    manifest.train,
                    manifest.val,
                    manifest.test,
                    manifest.seed,
                    manifest.created_at
                );
            }
        }
        Command::InspectImages {
            paths,
            max_files,
            out,
        } => {
            let report = inspect_images(paths, ImageLimits::default(), max_files)?;
            let json = serde_json::to_string_pretty(&report)?;
            println!(
                "Image preflight: inputs={} inspected={} skipped={}",
                report.total_inputs, report.inspected_count, report.skipped_count
            );
            if let Some(out) = out {
                if let Some(parent) = out.parent() {
                    if !parent.as_os_str().is_empty() {
                        fs::create_dir_all(parent)?;
                    }
                }
                fs::write(&out, json).with_context(|| {
                    format!("Cannot write image inspection report: {}", out.display())
                })?;
                println!("Report: {}", out.display());
            } else {
                println!("{json}");
            }
        }
        Command::ImageMakeDataset {
            out,
            classes,
            per_class,
            image_size,
            seed,
        } => {
            let manifest = generate_synthetic_images(&SyntheticImageConfig {
                out_dir: out.clone(),
                classes,
                per_class,
                image_size,
                seed,
            })?;
            println!(
                "Generated {} synthetic PNGs ({} classes x {}, {}x{}, seed {}) -> {}",
                manifest.total_images,
                manifest.classes.len(),
                manifest.per_class,
                manifest.image_size,
                manifest.image_size,
                manifest.seed,
                out.display()
            );
            println!("Manifest: {}", out.join("manifest.json").display());
        }
        Command::ImageTrain {
            data_dir,
            checkpoint,
            report,
            epochs,
            image_size,
            hidden_size,
            learning_rate,
            batch_size,
            l2,
            val_fraction,
            seed,
            augment,
        } => {
            let dataset = load_image_dataset(
                &data_dir,
                image_size,
                ImageLimits::default(),
                val_fraction,
                seed,
            )?;
            let config = ImageClassifierConfig {
                epochs,
                hidden_size,
                learning_rate,
                batch_size,
                l2,
                seed,
                augment,
            };
            let (checkpoint_file, training_report) = train_image_classifier(&dataset, &config)?;
            checkpoint_file.save(&checkpoint)?;
            write_json(&report, &training_report)?;
            let metadata = &training_report.metadata;
            println!(
                "Image classifier: classes={:?} train={} val={} best_epoch={}/{} train_accuracy={:.4} val_accuracy={:.4} val_loss={}",
                metadata.classes,
                metadata.train_count,
                metadata.val_count,
                metadata.best_epoch,
                metadata.epochs_run,
                metadata.train_accuracy,
                metadata.best_val_accuracy,
                metadata.best_val_loss
            );
            println!("Checkpoint: {}", checkpoint.display());
            println!("Report: {}", report.display());
        }
        Command::ImagePredict {
            checkpoint,
            image,
            top_k,
        } => {
            if top_k == 0 {
                anyhow::bail!("top_k must be >= 1");
            }
            let checkpoint = ImageClassifierCheckpoint::load(&checkpoint)?;
            let mut result = classify_image(&checkpoint, &image, ImageLimits::default())?;
            result.probabilities.sort_by(|a, b| {
                b.probability
                    .partial_cmp(&a.probability)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            result.probabilities.truncate(top_k);
            println!("{}", serde_json::to_string_pretty(&result)?);
        }
        Command::ImageVaeTrain {
            data_dir,
            checkpoint,
            report,
            epochs,
            image_size,
            hidden_size,
            latent_dim,
            learning_rate,
            beta,
            batch_size,
            val_fraction,
            seed,
        } => {
            let dataset = load_image_dataset(
                &data_dir,
                image_size,
                ImageLimits::default(),
                val_fraction,
                seed,
            )?;
            let config = VaeTrainConfig {
                epochs,
                hidden_size,
                latent_dim,
                learning_rate,
                beta,
                batch_size,
                seed,
            };
            let (checkpoint_file, training_report) = train_vae(&dataset, &config)?;
            checkpoint_file.save(&checkpoint)?;
            write_json(&report, &training_report)?;
            let metadata = &training_report.metadata;
            println!(
                "Image VAE: classes={:?} latent={} train={} val={} best_epoch={}/{} val_loss={} val_mse={} val_kl={}",
                metadata.classes,
                metadata.latent_dim,
                metadata.train_count,
                metadata.val_count,
                metadata.best_epoch,
                metadata.epochs_run,
                metadata.best_val_loss,
                metadata.final_val_mse,
                metadata.final_val_kl
            );
            println!("Checkpoint: {}", checkpoint.display());
            println!("Report: {}", report.display());
        }
        Command::ImageGenerate {
            checkpoint,
            out_dir,
            samples_per_class,
            scale,
            classes,
            seed,
        } => {
            let checkpoint_file = VaeCheckpoint::load(&checkpoint)?;
            let manifest = generate_images(
                &checkpoint_file,
                &checkpoint,
                &VaeGenerateConfig {
                    output_dir: out_dir.clone(),
                    samples_per_class,
                    scale,
                    seed,
                    classes: if classes.is_empty() {
                        None
                    } else {
                        Some(classes)
                    },
                },
            )?;
            println!(
                "Generated {} PNGs ({} classes x {}, {}x{}, seed {}) -> {}",
                manifest.items.len(),
                manifest.classes.len(),
                manifest.samples_per_class,
                manifest.width,
                manifest.height,
                manifest.seed,
                manifest.output_dir
            );
            println!("Manifest: {}", out_dir.join("manifest.json").display());
        }
        Command::Tune {
            config,
            grid,
            out,
            save_best,
        } => {
            let (cfg, root) = resolve_config(&config)?;
            let grid = load_grid(&grid)?;
            let out = resolve_path(&root, &out);
            let save_best = save_best.map(|path| resolve_path(&root, &path));
            let report = run_tuning(&cfg, &root, &grid, &out, save_best.as_deref())?;
            match &report.best {
                Some(best) => {
                    println!(
                        "Best of {} trials ({} failed): {} val_loss={} val_accuracy={} params={:?}",
                        report.n_trials,
                        report.n_failed,
                        best.model_type,
                        best.val_loss,
                        best.val_accuracy,
                        best.params
                    );
                }
                None => println!("All {} trials failed", report.n_trials),
            }
            println!("Tuning report: {}", out.display());
            if let Some(path) = save_best {
                println!("Best checkpoint: {}", path.display());
            }
        }
        Command::Cv { config, folds, out } => {
            let (cfg, root) = resolve_config(&config)?;
            let out = resolve_path(&root, &out);
            let report = run_cross_validation(&cfg, &root, folds, Some(&out))?;
            println!(
                "CV {} folds | model={} accuracy={:.4} +/- {:.4} loss={:.4} roc_auc={:?} -> {}",
                report.k,
                report.model_type,
                report.accuracy_mean,
                report.accuracy_std,
                report.loss_mean,
                report.roc_auc_mean,
                out.display()
            );
        }
        Command::Compare {
            checkpoints,
            split,
            out,
        } => {
            let report = compare_checkpoints(&checkpoints, &split, Some(&out))?;
            println!(
                "Comparison on {} (n={}) -> {}",
                report.split,
                report.n_samples,
                out.display()
            );
            for row in &report.results {
                println!(
                    "#{} {} | acc={:.4} loss={:.4} macro_f1={:.4} roc_auc={:?} | {}",
                    row.rank,
                    row.model_type,
                    row.accuracy,
                    row.loss,
                    row.macro_f1,
                    row.roc_auc_macro,
                    row.checkpoint
                );
            }
        }
        Command::Register {
            checkpoint,
            name,
            registry_dir,
        } => {
            let registry = ModelRegistry::new(&registry_dir);
            let info = registry.register_file(&name, &checkpoint, None)?;
            println!(
                "Registered {} v{} ({}) -> {}",
                name,
                info.version,
                info.model_type,
                registry.resolve(&name, Some(info.version))?.display()
            );
        }
        Command::Models { registry_dir } => {
            let registry = ModelRegistry::new(&registry_dir);
            let names = registry.list_names()?;
            if names.is_empty() {
                println!("No registered models in {}", registry_dir.display());
            }
            for name in names {
                let manifest = registry.manifest(&name)?;
                let versions: Vec<String> = manifest
                    .versions
                    .iter()
                    .map(|info| {
                        let marker = if info.version == manifest.active_version {
                            "*"
                        } else {
                            ""
                        };
                        format!("v{}{}({})", info.version, marker, info.model_type)
                    })
                    .collect();
                println!(
                    "{} | active=v{} | {}",
                    manifest.name,
                    manifest.active_version,
                    versions.join(" ")
                );
            }
        }
        Command::Activate {
            name,
            version,
            registry_dir,
            checkpoint_out,
        } => {
            let registry = ModelRegistry::new(&registry_dir);
            let info = registry.activate(&name, version)?;
            publish_checkpoint(&registry, &name, info.version, checkpoint_out.as_deref())?;
            println!("Activated {} v{} ({})", name, info.version, info.model_type);
        }
        Command::Rollback {
            name,
            registry_dir,
            checkpoint_out,
        } => {
            let registry = ModelRegistry::new(&registry_dir);
            let info = registry.rollback(&name)?;
            publish_checkpoint(&registry, &name, info.version, checkpoint_out.as_deref())?;
            println!(
                "Rolled back {} to v{} ({})",
                name, info.version, info.model_type
            );
        }
        Command::TrainText {
            input,
            checkpoint,
            report,
            epochs,
            learning_rate,
            hidden_size,
            max_vocab,
            seed,
        } => {
            let documents = read_text_documents(&input)?;
            let config = LanguageTrainConfig {
                epochs,
                learning_rate,
                hidden_size,
                max_vocab,
                seed,
            };
            let (model, metrics) = train_language_model(&documents, &config)?;
            let bundle = LanguageCheckpoint {
                model,
                config,
                report: metrics.clone(),
            };
            bundle.save(&checkpoint)?;
            if let Some(parent) = report.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            fs::write(&report, serde_json::to_vec_pretty(&metrics)?)?;
            let first = metrics
                .history
                .first()
                .map(|item| item.mean_loss)
                .unwrap_or_default();
            let last = metrics
                .history
                .last()
                .map(|item| item.mean_loss)
                .unwrap_or_default();
            println!(
                "Trained {} | vocab={} hidden={} pairs={} steps={} loss {:.5} -> {:.5}",
                metrics.model_type,
                metrics.vocabulary_size,
                metrics.hidden_size,
                metrics.training_pairs,
                metrics.trained_steps,
                first,
                last
            );
            if let Some(validation) = metrics.history.last() {
                println!(
                    "Document holdout: train_docs={} validation_docs={} validation_pairs={} validation_loss={:.5} validation_perplexity={:.3}",
                    documents.len().saturating_sub(metrics.validation_documents),
                    metrics.validation_documents,
                    metrics.validation_pairs,
                    validation.validation_loss.unwrap_or_default(),
                    validation.validation_perplexity.unwrap_or_default()
                );
            }
            println!("Language checkpoint: {}", checkpoint.display());
            println!("Training report: {}", report.display());
        }
        Command::GenerateText {
            checkpoint,
            prompt,
            max_new_tokens,
            temperature,
            seed,
        } => {
            let bundle = LanguageCheckpoint::load(&checkpoint)?;
            let generated = bundle
                .model
                .generate(&prompt, max_new_tokens, temperature, seed)?;
            println!("{generated}");
        }
        Command::TrainTransformerText {
            input,
            validation_input,
            checkpoint,
            report,
            epochs,
            learning_rate,
            d_model,
            n_heads,
            n_layers,
            max_seq_len,
            ff_hidden_size,
            max_vocab,
            batch_size,
            seed,
            use_rope,
        } => {
            let documents = read_text_documents(&input)?;
            let validation_documents = validation_input
                .as_ref()
                .map(|path| read_text_documents(path))
                .transpose()?;
            let config = TransformerTrainConfig {
                epochs,
                learning_rate,
                d_model,
                n_heads,
                n_layers,
                max_seq_len,
                ff_hidden_size,
                max_vocab,
                batch_size,
                seed,
                use_rope,
                early_stopping_patience: 0,
                select_best_validation_checkpoint: false,
            };
            let memory_estimate = TransformerDecoderLanguageModel::estimate_training_memory(
                &TransformerConfig {
                    d_model: config.d_model,
                    n_heads: config.n_heads,
                    n_layers: config.n_layers,
                    max_seq_len: config.max_seq_len,
                    ff_hidden_size: config.ff_hidden_size,
                    seed: config.seed,
                    use_rope: config.use_rope,
                },
                config.max_vocab,
                config.batch_size,
            )?;
            println!(
                "Preflight upper bound (max_vocab={}): params={} persistent={}B gradients={}B activations={}B peak~={}B CPU workers={}",
                config.max_vocab,
                memory_estimate.parameter_count,
                memory_estimate.persistent_model_bytes,
                memory_estimate.gradient_buffer_bytes,
                memory_estimate.activation_cache_bytes,
                memory_estimate.estimated_peak_training_bytes,
                memory_estimate.cpu_parallel_workers
            );
            let (model, metrics) = match validation_documents {
                Some(validation_documents) => train_transformer_language_model_with_split(
                    &documents,
                    &validation_documents,
                    &config,
                )?,
                None => train_transformer_language_model(&documents, &config)?,
            };
            let configured_batch_size = config.batch_size;
            TransformerCheckpoint {
                model,
                config,
                report: metrics.clone(),
            }
            .save(&checkpoint)?;
            if let Some(parent) = report.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            fs::write(&report, serde_json::to_vec_pretty(&metrics)?)?;
            let last = metrics.history.last();
            println!(
                "Trained {} | vocab={} params={} d_model={} heads={} layers={} context={} examples={} optimizer_updates={} batch_size={} cpu_workers={}",
                metrics.model_type,
                metrics.vocabulary_size,
                metrics.parameter_count,
                metrics.d_model,
                metrics.n_heads,
                metrics.n_layers,
                metrics.max_seq_len,
                metrics.trained_steps,
                metrics.optimizer_updates,
                configured_batch_size,
                metrics.cpu_parallel_workers
            );
            if let Some(last) = last {
                println!(
                    "Final metrics: train_loss={:.5} train_ppl={:.3} validation_loss={:.5} validation_ppl={:.3}",
                    last.train_loss,
                    last.train_perplexity,
                    last.validation_loss,
                    last.validation_perplexity
                );
            }
            println!("Transformer checkpoint: {}", checkpoint.display());
            println!("Transformer report: {}", report.display());
        }
        Command::ResumeTransformerText {
            train_input,
            validation_input,
            checkpoint,
            report,
            additional_epochs,
            learning_rate,
            batch_size,
        } => {
            let training_documents = read_text_documents(&train_input)?;
            let validation_documents = read_text_documents(&validation_input)?;
            let existing = TransformerCheckpoint::load(&checkpoint)?;
            let learning_rate = learning_rate.unwrap_or(existing.config.learning_rate);
            let batch_size = batch_size.unwrap_or(existing.config.batch_size);
            let resumed = resume_transformer_language_model_with_split(
                &existing,
                &training_documents,
                &validation_documents,
                additional_epochs,
                learning_rate,
                batch_size,
            )?;
            resumed.save(&checkpoint)?;
            if let Some(parent) = report.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            fs::write(&report, serde_json::to_vec_pretty(&resumed.report)?)?;
            let last = resumed.report.history.last();
            println!(
                "Resumed {} | total_epochs={} trained_examples={} optimizer_updates={} batch_size={}",
                resumed.report.model_type,
                resumed.config.epochs,
                resumed.report.trained_steps,
                resumed.report.optimizer_updates,
                resumed.report.batch_size
            );
            if let Some(last) = last {
                println!(
                    "Final metrics: train_loss={:.5} validation_loss={:.5} validation_ppl={:.3}",
                    last.train_loss, last.validation_loss, last.validation_perplexity
                );
            }
            println!("Transformer checkpoint: {}", checkpoint.display());
            println!("Transformer report: {}", report.display());
        }
        Command::ResumeTransformerChat {
            train_input,
            validation_input,
            checkpoint,
            output_checkpoint,
            report,
            additional_epochs,
            learning_rate,
            batch_size,
        } => {
            if output_checkpoint.exists() {
                anyhow::bail!("Refusing to overwrite an existing resumed SFT checkpoint");
            }
            let mut training_records = read_instruction_jsonl_partition(&train_input)?;
            let validation_records = read_instruction_jsonl_partition(&validation_input)?;
            let training_count = training_records.len();
            training_records.extend(validation_records);
            let validation_indices: Vec<usize> = (training_count..training_records.len()).collect();
            let training_indices: Vec<usize> = (0..training_count).collect();
            let existing = TransformerCheckpoint::load(&checkpoint)?;
            let learning_rate = learning_rate.unwrap_or(existing.config.learning_rate);
            let batch_size = batch_size.unwrap_or(existing.config.batch_size);
            let resumed = resume_transformer_instruction_model_with_split(
                &existing,
                &training_records,
                &training_indices,
                &validation_indices,
                additional_epochs,
                learning_rate,
                batch_size,
            )?;
            resumed.save(&output_checkpoint)?;
            if let Some(parent) = report.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            fs::write(&report, serde_json::to_vec_pretty(&resumed.report)?)?;
            let last = resumed.report.history.last();
            println!(
                "Resumed {} | total_epochs={} trained_examples={} optimizer_updates={} batch_size={}",
                resumed.report.model_type,
                resumed.config.epochs,
                resumed.report.trained_steps,
                resumed.report.optimizer_updates,
                resumed.report.batch_size
            );
            if let Some(last) = last {
                println!(
                    "Final metrics: train_loss={:.5} validation_loss={:.5} validation_ppl={:.3}",
                    last.train_loss, last.validation_loss, last.validation_perplexity
                );
            }
            println!("Source SFT checkpoint: {}", checkpoint.display());
            println!("Resumed SFT checkpoint: {}", output_checkpoint.display());
            println!("SFT resume report: {}", report.display());
        }
        Command::GenerateTransformerText {
            checkpoint,
            prompt,
            max_new_tokens,
            temperature,
            seed,
        } => {
            let bundle = TransformerCheckpoint::load(&checkpoint)?;
            let generated = bundle
                .model
                .generate(&prompt, max_new_tokens, temperature, seed)?;
            println!("{generated}");
        }
        Command::ConvertCheckpoint { input, output } => {
            let bundle = TransformerCheckpoint::load(&input)?;
            if output
                .extension()
                .map(|ext| ext.eq_ignore_ascii_case("safetensors"))
                .unwrap_or(false)
            {
                bundle.save_safetensors(&output)?;
            } else {
                bundle.save(&output)?;
            }
            println!(
                "Converted {} -> {} ({} params)",
                input.display(),
                output.display(),
                bundle.model.parameter_count()
            );
        }
        Command::EvaluateTransformerChat { checkpoint, input } => {
            let bundle = TransformerCheckpoint::load(&checkpoint)?;
            let records = read_instruction_jsonl_partition(&input)?;
            let (loss, perplexity, examples) =
                evaluate_transformer_instruction_model(&bundle.model, &records)?;
            println!(
                "test_loss={loss:.5} perplexity={perplexity:.3} records={} assistant_examples={examples}",
                records.len()
            );
        }
        Command::FinetuneTransformerChat {
            checkpoint,
            input,
            output_checkpoint,
            report,
            epochs,
            learning_rate,
            batch_size,
            seed,
            early_stopping_patience,
            select_best_validation_checkpoint,
        } => {
            let pretrained = TransformerCheckpoint::load(&checkpoint)?;
            if pretrained.report.task_type != "next_token_language_modeling" {
                bail!("Fine-tune requires a next-token pretrained checkpoint");
            }
            let records = read_instruction_jsonl(&input)?;
            let mut indices: Vec<usize> = (0..records.len()).collect();
            let mut split_rng = StdRng::seed_from_u64(seed);
            indices.shuffle(&mut split_rng);
            let validation_count = ((records.len() as f64 * DEFAULT_VALIDATION_FRACTION).ceil()
                as usize)
                .clamp(1, records.len() - 1);
            let (validation_indices, training_indices) = indices.split_at(validation_count);
            let mc = &pretrained.model.config;
            let config = TransformerTrainConfig {
                epochs,
                learning_rate,
                d_model: mc.d_model,
                n_heads: mc.n_heads,
                n_layers: mc.n_layers,
                max_seq_len: mc.max_seq_len,
                ff_hidden_size: mc.ff_hidden_size,
                max_vocab: pretrained.model.tokenizer.vocab_size(),
                batch_size,
                seed,
                early_stopping_patience,
                select_best_validation_checkpoint,
                use_rope: mc.use_rope,
            };
            let (model, metrics) = fine_tune_transformer_instruction_model_with_split(
                &pretrained.model,
                &records,
                training_indices,
                validation_indices,
                &config,
            )?;
            TransformerCheckpoint {
                model,
                config: config.clone(),
                report: metrics.clone(),
            }
            .save(&output_checkpoint)?;
            if let Some(parent) = report.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            fs::write(&report, serde_json::to_vec_pretty(&metrics)?)?;
            println!(
                "Fine-tuned {} | epochs_run={} best_epoch={} best_validation_loss={:.5} stopped_early={} optimizer_updates={}",
                output_checkpoint.display(),
                metrics.history.len(),
                metrics.best_epoch,
                metrics.best_validation_loss,
                metrics.stopped_early,
                metrics.optimizer_updates
            );
            println!("Fine-tuned checkpoint: {}", output_checkpoint.display());
            println!("Fine-tune report: {}", report.display());
        }
        Command::TrainTransformerChat {
            input,
            checkpoint,
            report,
            epochs,
            learning_rate,
            d_model,
            n_heads,
            n_layers,
            max_seq_len,
            ff_hidden_size,
            max_vocab,
            batch_size,
            seed,
            early_stopping_patience,
            select_best_validation_checkpoint,
            use_rope,
        } => {
            let records = read_instruction_jsonl(&input)?;
            let config = TransformerTrainConfig {
                epochs,
                learning_rate,
                d_model,
                n_heads,
                n_layers,
                max_seq_len,
                ff_hidden_size,
                max_vocab,
                batch_size,
                seed,
                use_rope,
                early_stopping_patience,
                select_best_validation_checkpoint,
            };
            let (model, metrics) = train_transformer_instruction_model(&records, &config)?;
            TransformerCheckpoint {
                model,
                config,
                report: metrics.clone(),
            }
            .save(&checkpoint)?;
            if let Some(parent) = report.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            fs::write(&report, serde_json::to_vec_pretty(&metrics)?)?;
            if let Some(last) = metrics.history.last() {
                println!(
                    "Trained {} | task={} assistant_targets={} validation_targets={} examples={} optimizer_updates={} batch_size={} cpu_workers={} train_loss(last)={:.5} validation_loss(last)={:.5} best_epoch={} best_validation_loss={:.5} stopped_early={}",
                    metrics.model_type, metrics.task_type, metrics.training_examples,
                    metrics.validation_examples, metrics.trained_steps,
                    metrics.optimizer_updates, metrics.batch_size,
                    metrics.cpu_parallel_workers,
                    last.train_loss, last.validation_loss,
                    metrics.best_epoch, metrics.best_validation_loss, metrics.stopped_early
                );
            }
            println!("Chat Transformer checkpoint: {}", checkpoint.display());
            println!("Chat training report: {}", report.display());
            println!("Generation prompt format: Người dùng: <câu hỏi>\\nHana:");
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("Error: {error:#}");
            ExitCode::FAILURE
        }
    }
}

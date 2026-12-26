//! Small language-model components implemented directly in Rust.
//!
//! The first model is a trainable neural bigram baseline. It is deliberately
//! small and is not presented as a Transformer or a general-purpose chatbot.

pub mod model;
pub mod tokenizer;
pub mod train;
pub mod transformer;

pub use model::NeuralBigramLanguageModel;
pub use tokenizer::Tokenizer;
pub use train::{
    read_instruction_jsonl, train_language_model, train_transformer_instruction_model,
    train_transformer_instruction_model_with_split, train_transformer_language_model,
    InstructionRecord, LanguageCheckpoint, LanguageTrainConfig, LanguageTrainReport,
    TransformerCheckpoint, TransformerTrainConfig, TransformerTrainReport,
};
pub use transformer::{TransformerConfig, TransformerDecoderLanguageModel};

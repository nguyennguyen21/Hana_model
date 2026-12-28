# Hana language model built from scratch

## Current implementation: neural bigram baseline

The first language model is implemented in `src/language/` without downloading or loading a pretrained model.

- `tokenizer.rs`: whitespace-token vocabulary learned from the supplied corpus; reserved PAD/UNK/BOS/EOS IDs.
- `model.rs`: randomly initialized token embeddings, a linear output projection, softmax next-token probabilities, cross-entropy loss and manual backpropagation.
- `train.rs`: deterministic document-level train/validation split, train-only vocabulary, SGD updates, train/validation loss and perplexity per epoch, and JSON checkpoint persistence.
- `main.rs`: `train-text` and `generate-text` CLI commands.
- Dashboard: **Language Model Lab · Từ đầu**, with corpus input, training parameters, checkpoint status and generation form.
- API: `GET /api/language`, `POST /api/language/train`, `POST /api/language/generate`.

The language checkpoint is stored under `models/language/`; reports are stored under `reports/language/`. This is deliberately separate from the tabular classifier checkpoint `models/checkpoints/best.json`.

## Run from PowerShell

Create a UTF-8 text corpus with at least two non-empty documents. Separate documents with one or more blank lines; line breaks inside a paragraph remain part of that same document. For example `data/raw/text/vi/education/hana_corpus.txt`, then run:

```powershell
cargo run --release -- train-text `
  --input data/raw/text/vi/education/hana_corpus.txt `
  --checkpoint models/language/first_model.json `
  --report reports/language/first_model_metrics.json `
  --epochs 30 `
  --learning-rate 0.05 `
  --hidden-size 32 `
  --max-vocab 4000 `
  --seed 42

cargo run --release -- generate-text `
  --checkpoint models/language/first_model.json `
  --prompt "hana hoc" `
  --max-new-tokens 24
```

The dashboard performs the same training and generation through the local Hana API. It does not need Ollama, Qwen, a cloud model, or an external provider key.

## Important limitations

This is a neural bigram model: the next-token distribution depends only on the immediately previous token. The tokenizer is whitespace-based, so Vietnamese syllables are currently treated as separate tokens. Complete documents are split deterministically into training and validation sets using an approximately 80/20 target, with at least one document in each set; the validation count is rounded up and capped so at least one training document remains. Consequently, small corpora can have a substantially larger validation fraction (for example, two documents produce a 50/50 split). The report records the actual `validation_fraction`. The vocabulary is fitted only on training documents and validation-only tokens become UNK. Validation loss/perplexity are measured after every epoch and do not update model weights. Small corpora can produce noisy validation results, and this simple model can have high validation loss. There is no multi-head self-attention, positional encoding, Transformer block, long-context memory, subword tokenizer, instruction tuning, preference alignment, or tool-use reasoning. It is a learning-system baseline, not a practical ChatGPT replacement.

## Experimental implementation: stacked decoder-only Transformer

Hana now also has a separate, randomly initialized decoder-only Transformer in `src/language/transformer.rs`. The stack supports 1–8 independently parameterized decoder blocks (`n_layers`); the dashboard starts with two blocks, while old configurations/checkpoints that omit `n_layers` default to one block.

- Learned token and positional embeddings.
- NFC-normalized character-level Byte Pair Encoding (BPE), with a fixed Vietnamese/ASCII fallback alphabet so common Vietnamese letters, tone marks, digits and punctuation absent from the training split do not become `<unk>`. The Transformer BPE vocabulary therefore requires `max_vocab >= 137`. Merge rules are trained only on the training-document split. Unicode scalar values are kept intact; a word-boundary marker lets decoding join subword pieces back into words. The legacy whitespace tokenizer remains available for the bigram model and older checkpoints.
- Every decoder block computes hidden states for every position in the sequence, with causal multi-head self-attention (each query can attend only to its prefix), not only the final token.
- Each block owns independent Q/K/V and attention-output projections, LayerNorm parameters, and a ReLU feed-forward network, with residual connections around attention and FFN stages.
- Explicit manual backpropagation traverses every position and every block in reverse order, including gradients accumulated into K/V projections from all later causal queries.
- Finite-difference tests cover parameters in both the first and last blocks; a two-block training test verifies that next-token loss decreases.
- AdamW updates with global gradient-norm clipping; optimizer moments are persisted in the Transformer checkpoint.
- Checkpoint loading validates architecture dimensions, parameter-vector length and finite parameter/optimizer values before the model can be used, preventing malformed checkpoint tensors from causing indexing panics.
- Document-level train/validation split, train-only vocabulary and per-epoch train/validation loss and perplexity. The split targets 80/20 but keeps at least one document in each partition; for small corpora the actual fraction can be higher and is recorded in the report.
- Transformer training reports `tokenizer_type: character_bpe`; older Transformer reports without this field deserialize as `whitespace_legacy`.
- Separate checkpoint/report storage under `models/language/transformer/` and `reports/language/transformer/`.
- API: `POST /api/language/transformer/train` and `POST /api/language/transformer/generate`; the Language Model Lab exposes training and generation forms.

This remains an educational, small-scale decoder, not a large-scale foundation model. Training currently processes one next-token prefix example at a time and has no dropout or batched sequence training. No large licensed corpus has been supplied or used. BPE applies Unicode NFC and lowercasing; it does not apply NFKC compatibility folding. Characters outside the fixed Vietnamese/ASCII fallback alphabet can still become `<unk>`. It must not be described as a production chatbot or a ChatGPT-level reasoner. The bigram and Transformer checkpoints are separate, and neither overwrites `models/checkpoints/best.json`.

## Instruction fine-tuning (assistant-only targets)

Hana has two distinct paths. The standalone CLI/direct-JSONL SFT path is experimental and initializes a fresh model; it is not the production conversation pipeline. The production path first trains the randomly initialized Hana Transformer on a verified pretraining corpus export, then fine-tunes a copy of that exact Hana checkpoint using the same export's reviewed Instruction SFT partition. It never imports a third-party base model. In both paths, prompt tokens are context only: loss and gradient updates are applied to assistant response tokens (including the final EOS token), not to the user's instruction.

Each non-empty JSONL line must be one JSON object with this schema:

```json
{"instruction":"Giải thích biến trong lập trình là gì?","input":"Ngữ cảnh bổ sung tùy chọn","response":"Biến là vùng nhớ có tên dùng để lưu trữ dữ liệu..."}
```

`input` may be omitted or set to an empty string. `instruction` and `response` are required and must not be empty. Blank lines are ignored. The parser rejects malformed JSON, unknown fields and fields larger than 64 KiB. At least two valid records are required so complete records can be held out for validation. Keep training and validation examples factually correct, diverse, licensed for use, and free of private data.

Example command (replace the input path with a real, reviewed dataset):

```powershell
cargo run --release -- train-transformer-chat `
  --input data/raw/text/vi/education/instructions.jsonl `
  --checkpoint models/language/chat/first_model.json `
  --report reports/language/chat/train_metrics.json `
  --epochs 10 `
  --learning-rate 0.001 `
  --d-model 32 `
  --n-heads 4 `
  --n-layers 2 `
  --max-seq-len 128 `
  --ff-hidden-size 128 `
  --max-vocab 4000 `
  --seed 42

cargo run --release -- generate-transformer-text `
  --checkpoint models/language/chat/first_model.json `
  --prompt "Người dùng: Giải thích biến trong lập trình là gì? Hana:" `
  --max-new-tokens 80 `
  --temperature 0.7
```

The report records `task_type: assistant_only_instruction_finetuning`; `training_examples` and `validation_examples` count assistant response targets, not prompt tokens. The checkpoint is stored separately from text-pretraining checkpoints and the tabular `models/checkpoints/best.json`. The local API exposes `POST /api/language/transformer/chat/train` for experimental direct SFT and `POST /api/language/transformer/chat/train-from-export` for the provenance-verified production path. The Language Model Lab exposes training status and a Chat surface that loads only a promoted Hana checkpoint. This establishes an SFT objective and end-to-end software path, but does not itself guarantee useful answers: model capacity, context length, corpus size/quality and held-out evaluation still determine quality. No third-party LLM provider is used to generate Hana Chat responses.

### Train from PowerShell

Use the same UTF-8 corpus format as above, with at least two documents separated by blank lines:

The Transformer CLI has been smoke-tested end to end with a six-document temporary Vietnamese corpus after the NFC/fallback-alphabet update: training created a 160-token checkpoint and JSON report, and generation accepted Vietnamese letters absent from the training split without mapping them to `<unk>`. This small smoke test verifies tokenization and execution only; generated text was not coherent enough to count as a language-quality evaluation and it is not the user's production corpus.

```powershell
cargo run --release -- train-transformer-text `
  --input data/raw/text/vi/education/hana_corpus.txt `
  --checkpoint models/language/transformer/first_model.json `
  --report reports/language/transformer/train_metrics.json `
  --epochs 10 `
  --learning-rate 0.001 `
  --d-model 32 `
  --n-heads 4 `
  --n-layers 2 `
  --max-seq-len 64 `
  --ff-hidden-size 128 `
  --max-vocab 4000 `
  --seed 42

cargo run --release -- generate-transformer-text `
  --checkpoint models/language/transformer/first_model.json `
  --prompt "hana hoc" `
  --max-new-tokens 24
```

## Next engineering milestones

1. Add byte fallback or a configurable multilingual alphabet for scripts and symbols outside Vietnamese/ASCII.
2. Add efficient batched sequence training, dropout, learning-rate scheduling, checkpoint resume controls, gradient accumulation and streamed epoch metrics.
3. Add deeper gradient/stability tests and benchmark memory/runtime across 1–8 blocks before increasing model width or context.
4. Train on a licensed, deduplicated Vietnamese/English corpus; measure hardware and memory requirements before scaling model size.
5. Connect the assistant-only instruction trainer to the API and Dashboard; add a curated evaluation set, retrieval grounding and safety checks before presenting the model as a usable chatbot.

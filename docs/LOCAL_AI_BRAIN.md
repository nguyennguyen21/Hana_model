# Hana Native Language Model - From Scratch

## Architecture policy

Hana Chat is generated only by Hana's own decoder-only Transformer checkpoint. The model parameters are initialized randomly by `TransformerDecoderLanguageModel::init`, pretrained by next-token prediction on an approved corpus export, then instruction-tuned (assistant-response tokens only) from that exact Hana checkpoint.

- No Ollama runtime or Ollama HTTP endpoint is part of the Chat request path.
- No Qwen, Llama, cloud LLM, OpenAI-compatible endpoint, or third-party base checkpoint is used.
- RAG may retrieve local Hana documents as evidence; it does not generate the answer.
- Conversation history and approved memories are formatted as context; the Hana Transformer generates the assistant response.
- Image generation (ComfyUI) and image embeddings (MobileCLIP) are separate image subsystems, not text-chat model providers.

## Training sequence

1. Build source documents and evidence-anchored instruction records in `data/language/corpus/`.
2. Keep every record pending until a qualified human reviewer checks source rights, privacy, factuality, safety, prompt quality and answer evidence.
3. Export the approved corpus once. Train/validation/test partitions are grouped by source `split_group`; test is never used for gradient updates.
4. Train a randomly initialized Hana Transformer from that export using next-token prediction. Record the export ID, corpus hash, partition hashes, architecture, seed and checkpoint hash.
5. Run Instruction SFT only against the exact same export and exact pretraining checkpoint. Loss is applied to assistant response tokens, not prompt tokens.
6. Run held-out evaluations, including the independent six-scenario conversation benchmark. Human-review the results before promotion.

## Run the native API

From the Hana project root in PowerShell:

```powershell
$env:HANA_ROOT = (Get-Location).Path
$env:BIND_ADDR = '127.0.0.1:8000'
cargo run -p hana-api
```

Open `http://127.0.0.1:8000/#chat`. The Chat interface remains locked until a production-approved Hana SFT checkpoint passes provenance and benchmark checks.

## Important limitation

The current Transformer is a small educational implementation, not a large foundation model. Training from random initialization means it starts with no pretrained linguistic knowledge. It must learn language patterns from the supplied, licensed corpus. A valid build or falling training loss does not prove conversational quality; held-out tests and human ratings are required.

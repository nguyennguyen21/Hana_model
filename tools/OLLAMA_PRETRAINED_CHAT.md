# Hana local pretrained chat

Hana can optionally use a real pretrained instruction model through a local
Ollama runtime. This is separate from `src/language/transformer.rs` and its
scratch-trained JSON checkpoints; the external tokenizer and weights are kept
inside Ollama and are not converted into Hana's incompatible checkpoint format.

## Model choice

- Default model: `qwen3:1.7b` (Qwen3-1.7B; Apache-2.0 model family).
- Intended first milestone: readable Vietnamese answers to simple identity,
  greeting and capability questions, then held-out general questions and
  multi-turn dialogue.
- Ollama endpoint: `http://127.0.0.1:11434` (loopback only).
- Hana API status: `GET /api/language/ollama/status`.
- Chat backend is opt-in: `HANA_CHAT_BACKEND=ollama`.

## Windows setup

1. Install Ollama for Windows from https://ollama.com/download/windows.
2. Open a new PowerShell window so the Ollama command is on PATH.
3. From the Hana project directory run:

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\tools\start-hana-ollama.ps1
   ```

The script checks the local Ollama server, pulls `qwen3:1.7b` only if missing,
then runs a smoke gate for Vietnamese identity, capability explanation,
basic arithmetic and two-turn name retention. It records the raw answers in
`reports/language/pretrained_smoke/`. The backend is enabled only if all four
checks pass. This smoke gate is not an independent held-out evaluation or
approval for fine-tuning/promotion. The script then starts the Hana API. It
refuses to terminate an API process already listening on port 8000.

## Safety and promotion policy

- Only loopback Ollama URLs are accepted; remote inference endpoints are not
  enabled by this adapter.
- If the configured pretrained runtime is unavailable, Hana returns an error
  instead of silently routing arbitrary prompts through the scratch Transformer.
- The native Hana SFT candidates remain experimental and are not promoted.
- A successful API response is not a quality approval. Evaluate Vietnamese
  correctness, relevance, refusal/uncertainty, hallucination, and multi-turn
  consistency on a held-out set before wider use.
- Fine-tuning Qwen3 into a Hana-specific model is a separate future step; this
  runtime adapter currently performs local inference only.

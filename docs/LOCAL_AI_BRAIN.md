# Hana Local AI Brain

## What is implemented

Hana's dashboard chat can call a local Ollama chat model through the Hana Axum API.

- `GET /api/ai/status` checks whether the local Ollama HTTP API is reachable and whether the configured model is installed.
- `POST /api/ai/chat` sends the recent conversation and a compact workspace snapshot to Ollama.
- The workspace snapshot contains prepared dataset metadata/quality, the latest legacy train/test summaries, recent experiment reports, and the currently served model.
- The system prompt requires Vietnamese answers to distinguish evidence, hypotheses, and recommendations; it also warns against claiming causation from correlation.
- The API accepts only `user` and `assistant` roles, limits conversation length, and does not accept a caller-supplied system prompt.

This is a grounded conversational assistant, not an autonomous agent yet. It can reason over the workspace snapshot supplied with each request, but it does not currently execute arbitrary tools, query the internet, train a new model from chat, or process raw image/audio/video assets.

## Local setup on Windows

Install or repair Ollama, then open a new PowerShell window and run:

```powershell
ollama pull qwen2.5:3b
ollama list
```

Ollama normally exposes its local API at `http://127.0.0.1:11434`. If the background service is not running, start it with:

```powershell
ollama serve
```

Configure Hana before starting the API if a different local model or host is needed:

```powershell
$env:HANA_LLM_MODEL = "qwen2.5:3b"
$env:HANA_OLLAMA_URL = "http://127.0.0.1:11434"
cargo run -p hana-api
```

No external AI-provider API key is required. `HANA_API_KEY`, if configured, is only Hana's optional server-access key.

## Verify

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/ai/status
```

Open `http://127.0.0.1:8000/#chat`. The Send button is enabled only when Ollama is reachable and the configured model is installed.

## API example

```powershell
$body = @{
  messages = @(
    @{ role = "user"; content = "Phân tích tình trạng dữ liệu và các báo cáo hiện có." }
  )
} | ConvertTo-Json -Depth 8

Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/ai/chat `
  -ContentType "application/json" -Body $body
```

## Current limitations

- Workspace context is a bounded snapshot of metadata and reports, not a full scan of all raw files.
- Model answers must still be checked; the LLM can make mistakes. Hana includes explicit instructions to disclose missing evidence.
- Raw images, audio, and video are currently stored separately and are not passed to this text model as multimodal input.
- No agentic tool execution or automatic corrective actions are enabled by this integration.

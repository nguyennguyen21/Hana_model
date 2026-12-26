# Hana – Core Chatbot Phase 1

## Implemented capabilities

- Persistent conversations under `data/language/conversations/<conversation_id>.json`.
- Independent conversation list, create, read, delete and message operations.
- Server-sent events (`text/event-stream`) with token deltas emitted by the from-scratch Transformer generation loop.
- Conversation history is supplied as context to later turns.
- When the prompt exceeds the checkpoint `max_seq_len`, older turns are compacted into a bounded extractive summary and the latest turns are retained.
- Explicit long-term memories are stored separately in `data/language/memory.json` and retrieved by lexical overlap with the current message. Memories are not mixed into training datasets.
- A small clarification heuristic asks for context for selected deictic references when a conversation has no history.
- Generation applies a modest recent-token repetition penalty and includes an instruction to state uncertainty rather than invent facts.

## API

- `GET /api/language/conversations`
- `POST /api/language/conversations` – `{ "title": "..." }`
- `GET /api/language/conversations/{conversation_id}`
- `DELETE /api/language/conversations/{conversation_id}`
- `POST /api/language/conversations/{conversation_id}/messages` – `{ "message": "...", "model_id": "optional", "max_new_tokens": 128, "temperature": 0.7 }`; returns SSE events `token`, `done`, or `error`.
- `GET /api/language/memories`
- `POST /api/language/memories` – `{ "content": "...", "category": "general" }`.

## Important limitations

- Long-term memory is currently user-curated; Hana does not silently extract personal facts from conversations.
- Memory retrieval is lexical, not semantic embedding search.
- Conversation summarization is extractive/heuristic, not a separately trained summarizer.
- Clarification detection covers a small set of ambiguous references, not general language understanding.
- Streaming is token-by-token from the local Transformer, but each token requires a model forward pass and can be slow on CPU.
- Prompt instructions and repetition penalties are safeguards, not a guarantee against hallucinations or repeated ideas.
- No claim is made that response quality is comparable to ChatGPT. That requires a substantial, verified Vietnamese training corpus and independent evaluation.

## Data separation

Conversation and memory files are runtime data. They are not automatically added to instruction datasets or training splits. The protected tabular checkpoint `models/checkpoints/best.json` is not used by these chat routes.

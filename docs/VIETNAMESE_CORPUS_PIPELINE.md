# Hana – Vietnamese multi-domain corpus and training plan

## 1. Audit baseline (2026-12-27)

- The project contains a hand-written Rust decoder Transformer and a character-level BPE tokenizer with NFC normalization and Vietnamese/ASCII fallback characters.
- Default Transformer configuration: `d_model=32`, `n_heads=4`, `n_layers=1`, `max_seq_len=64`, `ff_hidden_size=128`, seed `42`. The training defaults are 10 epochs, learning rate `0.001`, and maximum vocabulary `4000`.
- The model implementation currently caps `d_model` at 256, heads at 16, sequence length at 512, layers at 8, and total parameters at 5,000,000. The current training implementation uses `f64` parameters and manual CPU-side tensor operations; the inspected code has no CUDA/GPU training backend.
- At the default architecture and an upper-bound vocabulary of 4,000, the parameter layout is approximately 274,752 parameters. The actual count depends on the vocabulary learned from the training data and is recorded in each training report.
- The legacy instruction upload is limited to 5 MiB and 10,000 unique records. The provenance-aware Corpus Manager now accepts `text_document_record`, `instruction_record` and `dialogue_record`; it keeps source metadata outside the legacy three-field SFT rows.
- `data/raw/tabular/none/general/dataset.csv` is a 1,500-row synthetic tabular baseline with four numeric features and three classes. It is not Vietnamese language data and must not be used as evidence of chatbot capability.
- The first collection seed contains 44 unique Wikimedia Vietnamese text documents in 11/12 domains, pending manual review: 39 Wikipedia pages and 5 archived Wikinews pages. One duplicate page was removed. The collector regex found zero obvious email/phone/identity-number patterns; the Corpus Manager's independent privacy heuristic also reports zero flags after its numeric-range false-positive fix. This is a small seed set, not a representative training corpus.
- No real-source corpus has been approved, and no language-model checkpoint or real-corpus training run has been created. The synthetic tabular dataset remains unrelated to chatbot training.
- Local Knowledge Base/RAG code is present and currently uses BM25 lexical retrieval, not semantic embeddings.
- Machine observed: AMD Ryzen 7 8845HS, 8 cores/16 threads, 16 GiB RAM, NVIDIA RTX 4050 Laptop GPU with 6 GiB reported VRAM, and about 91.98 GiB free on the inspected C: drive. The current Rust language-model path does not use that GPU. Training duration cannot be estimated credibly before a representative corpus benchmark.
- Protected classifier checkpoint SHA-256 was verified as `9519FAA839DF50C5A3F4B2CA0A7AEB9BF880D96EAD5751C1A54FF9D1A129C70E` before corpus work.

## 2. Raw corpus contract

Use `schemas/vietnamese_corpus_record.schema.json` for source records. Each record must carry:

- stable `sample_id`, `language`, domain, task type and optional difficulty/tags;
- a source title, publisher, URL, explicit license identifier and license URL, access date, content SHA-256, and revision ID/timestamp when the source exposes them;
- review status, reviewer, review date, item-level license-evidence URL, factuality/safety checks and privacy check;
- one of: raw `text` for next-token pretraining, an instruction/input/response example, or a multi-turn user/assistant message sequence.

Records with `review.status != "approved"`, missing provenance/license, failed privacy checks, or an incompatible license are not eligible for training. Never invent source URLs, license details, citations, or sample content. Keep original source files immutable under `data/raw/`; write normalization and training exports to separate derived folders.

## 3. Domain taxonomy

| Domain ID | Scope |
|---|---|
| `education` | General knowledge, school and university learning |
| `technology` | Software, programming, computer science and AI |
| `science_engineering` | Natural sciences and engineering |
| `mathematics` | Arithmetic, algebra, statistics and applied mathematics |
| `business` | Economics, business, accounting and finance |
| `law_society` | Law, public administration and social topics |
| `health` | Health and daily-life information; high-risk answers need stricter review |
| `communication_creativity` | Conversation, writing and creative tasks |
| `general` | Cross-domain or genuinely general examples |
| `entertainment` | Film, music, games, performing arts and culture |
| `news` | Current affairs and public-interest reporting; requires explicit reuse permission for each publisher/source |
| `other` | Material that does not fit another domain; requires manual classification |

## 4. Data separation and conversion

1. Preserve source documents and source records in `data/raw/text/vi/<domain>/` with a manifest.
2. Validate JSON Schema, UTF-8/NFC, required provenance, license eligibility, review state, duplicate IDs/content, and privacy before normalization.
3. Store approved normalized records separately; retain a sidecar mapping every training row back to `sample_id`, source hash, license and review record.
4. Group related records using `split_group` (same source passage, dialogue, paraphrase family or near-duplicate group) before splitting. Do not allow a group to cross train/validation/test.
5. Export `text_document_record` as a separate pretraining partition and export only reviewed instruction/dialogue records as SFT. Keep the source sidecars and `split_group` mapping.
6. Train the decoder Transformer from random initialization using only pretraining `train`; use `validation` for monitoring and hold `test` until post-training evaluation.
7. Create extractive SFT candidates only from approved source documents; these candidates remain pending until a human reviews them. Continue training from the pretraining checkpoint with the same tokenizer and architecture.
8. Keep evaluation cases in the separate evaluation-set store. Never train or select checkpoints using test records.

## 5. Implemented corpus workflow (2026-12-27)

- `POST/GET /api/language/corpus` accepts JSONL and lists imported corpora. Upload checks UTF-8, the Draft 2020-12 schema, duplicate IDs/content after NFC normalization, and basic privacy indicators. Original bytes are written to `source.jsonl`; the manifest stores its SHA-256.
- `GET /api/language/corpus/{id}` verifies the source hash and returns review metadata; `/quality` reports domain/task counts and review/privacy counters.
- `POST /api/language/corpus/{id}/review` stores review decisions in `manifest.json`, not in the immutable source. Marking a license verified now requires an HTTP(S) evidence URL for that individual item; approval also requires privacy, factuality and safety confirmations, a license in the conservative allowlist, and no hit from the personal-data heuristic. The evidence URL is retained in the review record and review event and copied into export sidecars through the review metadata.
- `POST /api/language/corpus/{id}/derive-sft` creates a separate pending-review SFT candidate corpus from approved text documents. It copies source metadata and `split_group`; the answer is the first two source sentences, not model-generated content.
- `POST /api/language/corpus/{id}/export` exports only approved records to `data/language/corpus/exports/<export_id>/`. Instruction records become assistant SFT rows; dialogue records become one target per assistant turn with preceding conversation context. User turns are context only. Approved `text_document_record` records are exported separately as `pretrain_{train,validation,test}.jsonl` for next-token pretraining; they are never silently converted into invented question/answer pairs.
- Export assigns a stable split from `split_group` and seed using 80/10/10 hash buckets, and writes SFT files, pretraining text files, sidecars and `manifest.json`. Sidecars map every output row to sample ID, source hash, license, reviewer and split group. Small corpora may leave one or more splits empty; these are hash buckets, not guaranteed stratified sample ratios.
- The dashboard Corpus Manager exposes upload, source/license inspection, item-level license-evidence URL capture, review confirmation, extractive SFT candidate creation, export, pretraining and instruction fine-tuning actions.
- Transformer pretraining accepts `export_id` directly, verifies source/file/sidecar hashes and source-group separation, uses train/validation only, evaluates test once after training, and saves to `models/language/transformer/`.
- SFT fine-tuning accepts the same export, verifies the SFT partitions, continues from a next-token checkpoint without replacing its tokenizer/architecture, trains on SFT train, monitors validation, evaluates SFT test without gradient updates, and saves a candidate separately to `models/language/chat/`. A candidate remains `candidate_pending_approval`; it cannot be used by production chat and does not change `latest.json` until an explicit human promotion request passes checkpoint-hash, SFT test-evaluation, export-manifest, base-checkpoint and pretraining-task checks plus a reviewed six-domain conversation benchmark. The benchmark must be a locked `test` partition, match the exact candidate checkpoint hash, include all six categories, source references and scoring rubrics, and have a human rating for every case. Its run hash is stored in the candidate report; post-promotion ratings are immutable. Promotion is audited with reviewer, notes, benchmark run ID, timestamp and checkpoint hash.
- Hana Evaluation Center stores separate `validation` and `test` partitions (default `validation`), benchmark categories (`conversation`, `general_knowledge`, `reasoning`, `coding`, `rag_citations`, `multi_turn_memory`), source references and scoring rubrics. Validation sets can be rerun during development; each test set is locked after one successful run. Runs retain checkpoint/set hashes and per-category exact-match summaries. RAG reports expected-source retrieval hit rate, citation-use rate, abstention accuracy and grounding pass rate; these retrieval/citation/heuristic metrics do not prove semantic entailment or factual correctness. Multi-turn context is currently supplied in the case input, not persisted as a verified long-term memory benchmark.
- API tests cover immutable source bytes, approval gating, export hashes, dialogue-turn conversion, group isolation, random-init pretraining, held-out evaluation, and continuing SFT from the pretrained checkpoint. Test fixtures do not represent a real-world corpus-quality result.
- The local Knowledge Base API and dashboard accept text documents with title, publisher, source URL, license and license URL. Documents remain pending until reviewed; retrieval excludes pending/rejected documents and re-checks both source and derived-chunk SHA-256 on every search.
- Search uses a local BM25 lexical ranker over overlapping character chunks. Results carry stable document/chunk citation IDs, source URL, license, source hash and snippet. The instruction-chat endpoint retrieves approved chunks and returns citation metadata with its streamed completion; the UI displays source links.

## 6. Remaining gaps before a real training run

- The personal-data check is heuristic and must not replace human privacy review. Exact duplicate checks do not identify paraphrases or near-duplicates; maintain reliable `split_group` values for related material.
- The license allowlist is intentionally narrow. Verify the actual source license and attribution requirements; a URL or license label supplied by an uploader is not proof of permission. VOER states CC BY 3.0 unless an item says otherwise; Wikisource requires item-level public-domain/CC BY-SA review. The VLSP 2025 legal corpus is gated and CC BY-NC-SA 4.0 for non-commercial research, so it is not currently eligible under Hana's allowlist. WanJuan-Vietnamese declares CC BY 4.0 but warns that subsets may have other licenses and is too large for an unreviewed bulk import.
- A discovery-only VOER review queue is stored at `data/raw/text/vi/voer_review_queue.json`. It lists three observed pages (Kinh Tế Lượng, Hệ quản trị cơ sở dữ liệu, Giáo trình enzyme) with provisional domain mappings. The individual page footers inspected display VOER's default CC BY 3.0 notice, but this does not resolve rights in quoted textbooks, third-party data, diagrams or images. These pages have not been collected into the corpus; item exceptions, author/revision metadata, third-party rights and privacy/factuality/safety remain unverified. VOER says copyright remains with the respective authors. Do not treat the queue as approved training data.
- `tools/collect_voer_allowlisted.ps1` accepts only queue IDs from that file and refuses to fetch unless a human has recorded `cleared_for_collection`, reviewer, review timestamp and item-level rights evidence. It preserves raw HTML and hashes, emits a pending candidate JSONL/manifest, and never imports or approves records. Collection authorization is not training authorization; extracted text still requires separate content/third-party/PII/factuality/safety review.
- `tools/audit_vietnamese_near_duplicates.ps1` reports candidate pairs using Jaccard similarity over normalized token shingles. It is a human-review aid only and never changes or removes source records.
- The on-disk taxonomy contains 12 domains and the corpus schema accepts all 12. `news` currently contains historical Wikinews archive articles only. `Wn/vi` is an Incubator test wiki: Incubator documentation specifies CC BY-SA 4.0 for test-wiki pages but notes that Wikinews projects commonly use CC BY 2.5, so each page/revision must be checked. Current-news pages need explicit publisher reuse/training permission. `other` is a catch-all label and needs manual source selection.
- The candidate seed is only 44 records across eleven domains. It is not enough to train a useful general chatbot. One domain (`other`) still needs a source and manual classification.
- Candidate records have been imported into persistent Corpus Manager as `hana-corpus-1798363499-1`; all 44 remain pending, zero are approved, zero have item-level license verification and zero have a human privacy check. Consequently there is no real approved pretraining split, no real SFT split, and no valid real-corpus test score to report.
- Current RAG is lexical BM25, not semantic embedding retrieval. Chunking is character-based and the index is rebuilt from approved chunk files for each query; benchmark and optimize this before a large knowledge base.
- The small Transformer may not follow grounding instructions reliably. Citation metadata identifies retrieved evidence, but does not prove that every generated claim is entailed by a cited snippet. Add automated citation-entailment and abstention evaluations before relying on it.
- Benchmark CPU training and generation on a small, approved sample before scaling. A 6 GiB GPU is present, but the inspected Rust Transformer does not currently use it.
- Add per-domain, multi-turn, factuality, abstention, repetition and citation-grounding evaluations before claiming broad Vietnamese capability.

## 7. Protected artifacts

Do not overwrite or delete `models/checkpoints/best.json`. Its verified audit SHA-256 is recorded above. Language-model checkpoints belong under a separate language-model directory and must not share the classifier checkpoint path.


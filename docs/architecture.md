# Architecture

Status: **approved design (Phase 0)**. Sections describe the target system; implementation
status is tracked in [roadmap.md](roadmap.md).

## 1. Problem definition

Businesses and individuals hold large volumes of documents — invoices, receipts, application
forms, notices, letters — in English, Hindi and Gujarati, often as poor-quality scans or phone
photos, frequently mixing printed and handwritten text. Plain OCR returns unstructured text
and ignores layout, script mixing and handwriting. Users need:

1. Text recovered reliably from printed **and** handwritten content in all three scripts.
2. Document structure understood (titles, tables, form fields, signatures, stamps).
3. Key fields extracted, normalized and **validated**, with uncertain values flagged for review.
4. Documents searchable and answerable in natural language, with answers traceable to the
   exact page region they came from.

## 2. Users and user requirements

| User | Needs |
|---|---|
| Document operator | Upload documents, see progress, review and correct extracted fields |
| Analyst | Search across documents, filter by type/date/language, export results |
| Any user | Ask questions about their documents and verify answers via citations |
| Administrator | See model versions, system health, audit history |

## 3. Scope

### In scope

- Inputs: PDF (born-digital and scanned), PNG, JPG; multi-page.
- Scripts: Latin (English), Devanagari (Hindi), Gujarati — printed and handwritten,
  including mixed-script pages.
- Document types with dedicated extraction: invoice, receipt, form. Others are processed as
  `generic` (layout, text, search, Q&A — no field extraction).
- Preprocessing, layout detection, script identification, printed OCR, handwriting
  recognition, table structure, reading order.
- Field extraction, normalization, rule-based validation, human review and correction.
- Hybrid search and document-grounded Q&A with a local LLM.
- REST API, React dashboard, authentication, per-user data isolation.
- Training/fine-tuning of the custom models listed in [models.md](models.md), with evaluation
  on held-out data.
- ONNX export, CPU quantization benchmarks, CI, Docker images built in CI.

### Out of scope (initial version)

- Other Indic scripts (Bengali, Tamil, …) — the design allows adding them later.
- Real-time camera capture, mobile apps.
- Multi-tenant organizations, role hierarchies beyond `user` / `admin`.
- Paid cloud services; GPU inference.
- Running Docker locally (the development machine cannot run it; see
  [decision 0011](decisions/0011-native-development-docker-ready.md)).
- Claims of reliable handwriting recognition for every style — accuracy is measured and
  reported per script.

## 4. MVP definition

The MVP is complete when a user can, on the development machine:

1. Log in, upload a multi-page PDF or image, and watch its processing status.
2. Get page-level results: layout regions, text with script and confidence, tables.
3. Get typed, validated fields for invoices/receipts/forms with review flags.
4. Correct a field and see the change recorded.
5. Search documents and ask a question that returns a cited answer.

…with every stage backed by a model or algorithm that has documented, measured accuracy.

## 5. Functional requirements

| ID | Requirement |
|---|---|
| F1 | Upload PDF/PNG/JPG; validate type by content, size (≤ 20 MB) and pages (≤ 50) |
| F2 | Asynchronous processing with status: queued, processing, completed, partial, failed |
| F3 | Use embedded PDF text when present; OCR scanned pages |
| F4 | Configurable preprocessing (orientation, deskew, denoise, binarize, perspective) |
| F5 | Layout detection with confidence per region |
| F6 | Script identification per text region (Latin / Devanagari / Gujarati) |
| F7 | Printed OCR per script with word boxes and confidence |
| F8 | Handwriting recognition per script with confidence |
| F9 | Table structure recovery |
| F10 | Multi-column reading order |
| F11 | Document type classification |
| F12 | Field extraction, normalization (dates, amounts, Indic digits) and validation |
| F13 | Manual correction of fields with audit trail |
| F14 | Export results as JSON and CSV |
| F15 | Keyword, semantic and hybrid search with filters |
| F16 | Streaming Q&A with citations; explicit "not found in documents" answers |
| F17 | Authentication, refresh-token rotation, logout |
| F18 | Strict per-user data isolation |

## 6. Non-functional requirements

| Area | Target |
|---|---|
| Hardware | Runs fully on a 4-core CPU with 16 GB RAM; no GPU required for inference |
| Memory | Whole stack under ~6 GB RAM in normal operation |
| Latency (targets, to be measured) | Born-digital page < 2 s; scanned printed page < 10 s; Q&A first token < 15 s |
| Reliability | A failing page does not fail the document; jobs retry with backoff; crashed jobs are recovered |
| Security | See [security.md](security.md) |
| Observability | Structured JSON logs with request/job IDs; per-stage timings stored |
| Privacy | No document content in logs; local LLM — content never leaves the machine |
| Maintainability | Typed code (mypy strict, TS strict), tests per layer, decision records |
| Portability | Configuration only via environment variables; Docker-ready |
| Honesty | Every reported metric states dataset, split and hardware; nothing is estimated in place of measurement |

## 7. System view

```
┌──────────────┐   HTTP/JSON    ┌────────────────────┐
│ React (Vite) │ ─────────────▶ │ API (FastAPI)      │  auth, upload, results,
│  dashboard   │ ◀── SSE stream │                    │  search, Q&A streaming
└──────────────┘                └─────────┬──────────┘
                                          │ SQL
                     ┌────────────────────▼─────────────────────┐
                     │ PostgreSQL 18 + pgvector                  │
                     │ data · JSONB results · full-text · vectors│
                     │ · job queue (SKIP LOCKED)                 │
                     └────────────────────▲─────────────────────┘
                                          │ claims jobs
┌──────────────┐   reads/writes  ┌────────┴───────────┐   HTTP   ┌──────────┐
│ File storage │ ◀─────────────▶ │ Worker (pipeline)  │ ───────▶ │ Ollama   │
│ (local disk) │                 │ ONNX models, lazy  │          │ local LLM│
└──────────────┘                 └────────────────────┘          └──────────┘
```

- **One Python codebase, two entry points** (`api`, `worker`) — a modular monolith
  ([decision 0001](decisions/0001-modular-monolith.md)).
- The **API never runs models**; it stays responsive and stateless.
- The **worker** runs the pipeline, loads models lazily, caps ONNX Runtime threads to the
  available cores, and talks to Ollama for LLM calls.
- **PostgreSQL** is the only stateful service besides file storage
  ([decision 0002](decisions/0002-postgresql-pgvector.md)).

## 8. Processing pipeline

```
upload ─▶ validate (magic bytes, size, page count) ─▶ store original ─▶ enqueue job

per page:
  render (pypdfium2) ─▶ embedded text layer? ─yes─▶ use digital text ───────────────┐
                               │ no                                                   │
  preprocess: orientation ▶ deskew ▶ denoise/binarize (configurable)                  │
  layout detection (YOLO) ─▶ regions                                                  │
  for each text region:                                                               │
      script identification (Latin / Devanagari / Gujarati)                           │
      printed     ─▶ text detection ▶ script-specific recognizer                      │
      handwritten ─▶ line/word segmentation ▶ TrOCR (en) / CRNN-CTC (hi, gu)          │
  tables ─▶ structure model + OCR'd cells                                             │
  reading order (multi-column aware) ◀────────────────────────────────────────────────┘

document level:
  assemble DocumentResult (pages ▸ regions ▸ lines ▸ words; box, script, confidence, source)
  classify document type ─▶ extract fields (rules + geometry; LLM-assisted, rule-validated)
  normalize + validate ─▶ flag low-confidence / invalid fields for review
  persist ─▶ chunk text (keeping page + box) ─▶ embed ─▶ index (full-text + pgvector)
  job: succeeded | partially succeeded | failed
```

Design rules:

- Each stage is a function with typed input and output — testable, swappable, benchmarkable.
- Stages are idempotent; a retried job overwrites, never duplicates.
- Errors are recorded per page; the document becomes `partial` instead of failing outright.
- Each stage records its duration; latency claims come from these measurements.

## 9. Job queue

Implemented in PostgreSQL ([decision 0003](decisions/0003-postgres-job-queue.md)):

- `jobs` rows move `queued → running → succeeded | failed`.
- Workers claim with `SELECT … FOR UPDATE SKIP LOCKED` — no double processing, scales to
  multiple workers without code changes.
- Heartbeats mark live jobs; jobs whose heartbeat expires are re-queued.
- Failed attempts retry with exponential backoff up to `max_attempts`.
- Implementation (`jobs/queue.py`, `worker.py`): each worker runs one job at a time and
  sends a heartbeat every 15 s; every 60 s a worker re-queues jobs silent for 5 minutes.
  Backoff is 30 s, 60 s, 120 s… capped at 15 minutes; recovery also counts as an attempt,
  so a job that keeps crashing its worker ends `failed`. A missing source file fails at once.
- Pipeline v0 (`pipeline/`): pages with a real text layer (10 or more characters) use it
  directly; other pages and images go to PP-OCR (RapidOCR, the bundled PP-OCRv6 small
  models). Every page is saved as soon as it finishes, so status polling shows progress.
- The UI polls a lightweight status endpoint; SSE is used only for Q&A streaming.

## 10. Search and question answering

```
question ─▶ embed ─▶ hybrid retrieval (current user's documents only)
                       ├─ pgvector cosine similarity
                       └─ full-text + trigram (exact terms, numbers, IDs)
                     ─▶ Reciprocal Rank Fusion ─▶ top-k chunks (document, page, boxes)
         ─▶ prompt: answer only from sources, cite them, say when not found
         ─▶ Ollama (streamed) ─▶ API (SSE) ─▶ UI with clickable citations
```

- Hybrid retrieval because vector search misses exact identifiers and keyword search misses
  paraphrases ([decision 0010](decisions/0010-hybrid-search.md)).
- Citations returned by the LLM are checked against the retrieved chunk IDs; unknown
  citations are removed.
- The LLM runs locally ([decision 0004](decisions/0004-local-llm-ollama.md)).

## 11. Module responsibilities (backend)

| Module | Responsibility | May depend on |
|---|---|---|
| `core` | Settings, logging, DB session, error types, password/JWT helpers | — |
| `auth` | Users, login, token issue/rotation/revocation | core |
| `documents` | Upload, file validation, storage, listing, results, corrections, export | core, jobs, pipeline types |
| `jobs` | Queue: enqueue, claim, heartbeat, retry, recovery | core |
| `pipeline` | Orchestration and `DocumentResult` types | vision, ocr, extraction, search, core |
| `vision` | PDF rendering, preprocessing, layout, script ID, reading order | inference, core |
| `ocr` | Printed OCR, handwriting, tables | inference, core |
| `extraction` | Classification, field extractors, normalization, validation | llm, core |
| `search` | Chunking, embeddings, hybrid retrieval, Q&A | inference, llm, core |
| `llm` | Provider interface and Ollama implementation | core |
| `inference` | Model registry (cards, checksums), ONNX Runtime sessions | core |

Dependency direction: `router → service → domain modules → inference / core`. Lower layers
never import upward. Production code never imports from `ml/`.

## 12. Repository structure

```
docuvision-ai/
├── .github/
│   ├── workflows/ci.yml          lint, type-check, tests on every push
│   └── dependabot.yml
├── backend/
│   ├── pyproject.toml · uv.lock · Dockerfile
│   ├── migrations/               Alembic
│   ├── src/docuvision/
│   │   ├── main.py · worker.py   entry points
│   │   ├── core/ auth/ documents/ jobs/ pipeline/ vision/
│   │   ├── ocr/ extraction/ search/ llm/ inference/
│   └── tests/  unit/ · integration/ · api/ · regression/ · fixtures/
├── frontend/
│   ├── package.json · vite.config.ts · tsconfig.json · Dockerfile
│   └── src/  api/ · auth/ · components/ · pages/ · test/
├── ml/
│   ├── pyproject.toml            heavy training dependencies, never deployed
│   └── data_prep/ · training/ · evaluation/ · export/
├── models/                       model cards tracked; weights ignored
├── docs/
├── compose.yaml · .env.example · .pre-commit-config.yaml
├── .editorconfig · .gitattributes · .gitignore
└── README.md
```

Conventions inside API-facing modules (files exist only when needed):

| File | Responsibility |
|---|---|
| `router.py` | HTTP concerns only: parse, call service, shape response |
| `service.py` | Business logic, framework-independent |
| `models.py` | SQLAlchemy tables |
| `schemas.py` | Pydantic request/response models |
| `dependencies.py` | FastAPI dependencies (current user, services) |
| `exceptions.py` | Domain errors mapped to the common API error format |

Training/serving separation: `ml/` produces an ONNX file plus a **model card** (version,
classes or character set, input size, dataset, metrics, SHA-256). The backend loads models
only through the registry, which verifies the checksum against the card. See
[decision 0005](decisions/0005-onnx-runtime-cpu-inference.md).

## 13. Cross-cutting concerns

- **Configuration:** `pydantic-settings`; environment variables only (`.env` in development).
  Paths (`DATA_ROOT`, `STORAGE_ROOT`, `MODELS_ROOT`) and service URLs (`DATABASE_URL`,
  `OLLAMA_URL`) are never hardcoded.
- **Logging:** JSON logs with request ID and job ID; document text and field values are never
  logged.
- **Errors:** one error envelope for every API error (see [api.md](api.md)).
- **Isolation:** every query is scoped by `owner_id` inside the service layer.
- **Multilingual text:** Unicode NFC normalization everywhere; Gujarati (૦–૯) and Devanagari
  (०–९) digits normalized before numeric validation.

## 14. Related documents

[Database](database.md) · [API](api.md) · [Models](models.md) · [Datasets](datasets.md) ·
[Security](security.md) · [Testing](testing.md) · [Deployment](deployment.md) ·
[Roadmap](roadmap.md) · [Decisions](decisions/)

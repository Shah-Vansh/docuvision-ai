# Roadmap

Status: **approved plan (Phase 0)**. Updated at the end of every phase.

## Approach

1. Build a thin end-to-end system first (upload → OCR → results → UI), then replace and
   improve one stage per phase. The application works end to end from Phase 1 onward.
2. Single-developer workflow: work is committed and pushed directly to `main`. Each completed
   phase is tagged as a release.
3. Each phase ends with a learning note in [learning/](learning/) covering what was used, how
   it works internally, its versions/variants, the alternatives not chosen and why, common
   mistakes and interview questions.

## Phases

| Phase | Deliverable | Learning focus | Estimate (working days) | Status |
|---|---|---|---|---|
| 0 | Architecture, decisions, datasets, models, database, API, security, testing, deployment, roadmap | System design, decision records | 1 | Done |
| 1 | Repository tooling; FastAPI app; PostgreSQL schema + migrations; auth; Postgres job queue + worker; upload validation; PDF rendering + text layer; baseline OCR; results API; minimal React UI; CI; IndicDLP subset script | FastAPI, Pydantic, SQLAlchemy, Alembic, JWT, job queues, PDF internals | 2–3 | Done |
| 2 | Configurable OpenCV preprocessing with measured OCR impact; orientation model | Image processing, thresholding, projection-profile deskew, homography | 1–2 | Done |
| 3 | Layout dataset preparation and class mapping; YOLO training on Kaggle; ONNX export; integration; mAP report vs IndicDLP baseline | YOLO family, detection metrics, transfer learning | 3–4 | In progress (baseline comparison pending) |
| 4 | Script identification model; region-aware printed OCR; Gujarati recognizer benchmark and fine-tuning; tables; reading order | Text detection/recognition architectures, CTC, OCR engines compared | 4 | Planned |
| 5 | Synthetic handwritten pages; handwriting segmentation; TrOCR fine-tuning (English); CRNN-CTC (Hindi, Gujarati); CER/WER report | Transformers, encoder–decoder models, tokenization, CRNN-CTC vs TrOCR | 6–7 | Planned |
| 6 | Document classification; field extraction; normalization; validation; review flags; corrections | Rules vs layout models vs LLM extraction | 2–3 | Planned |
| 7 | Chunking, multilingual embeddings, hybrid search; Ollama integration; streamed cited Q&A; LLM benchmark | Embeddings, RAG, vector indexes, quantized LLMs | 3–4 | Planned |
| 8 | Full dashboard: viewer with box overlays, fields and corrections, search, Q&A, history | React/TypeScript patterns, state, API integration | 3 | Planned |
| 9 | Security hardening; end-to-end and regression suites; quantization benchmarks; Dockerfiles + Compose built in CI; final docs | ONNX Runtime, quantization, Docker, CI/CD, edge deployment path | 2 | Planned |
| 10 | Research reproduction report (TrOCR on IAM vs the original paper); interview preparation | Reading and reproducing papers | 1 | Planned |

Total estimate: **roughly 32–36 working days**. The main external constraints are GPU
training time on Kaggle and dataset availability.

## Milestones

| Milestone | Definition | After phase |
|---|---|---|
| M1 — Walking skeleton | Upload a PDF/image and see extracted text in the UI | 1 |
| M2 — Own layout model | Trained layout model in the pipeline with a published mAP | 3 |
| M3 — Three-script OCR | Printed and handwritten text in English, Hindi, Gujarati with CER/WER | 5 |
| M4 — Validated fields | Typed, validated fields with review and correction | 6 |
| M5 — Grounded Q&A | Cited answers over the user's documents | 7 |
| M6 — Release candidate | Full dashboard, tests, benchmarks, CI-built images, complete docs | 9 |

## Risks

| Risk | Impact | Mitigation |
|---|---|---|
| No usable GPU locally | Training impossible locally | Kaggle/Colab training; CPU-only inference by design |
| Docker unavailable locally | No local container runs | Native development; images built and tested in CI |
| Weak Gujarati support in existing OCR | Poor Gujarati text | Benchmark candidates; fine-tune on Mozhi + synthetic data |
| Indic handwriting accuracy | Unreliable handwritten Hindi/Gujarati | CRNN-CTC on IIIT data; confidence-based review flags; honest reporting |
| Small LLM quality in Gujarati | Weaker Gujarati answers | Strong retrieval, quoted citations, benchmark multilingual/Indic models |
| CPU latency | Slow processing | Text-layer shortcut, small models, INT8 quantization, lazy loading |
| Disk space (~45 GB free) | Cannot store full datasets | Subsets, delete archives after extraction, datasets outside repo |
| Dataset access (IAM site unreachable) | Missing full-page English handwriting | IAM-line mirror for recognition; synthetic pages for segmentation |
| Licensing (AGPL Ultralytics, non-commercial datasets) | Limits commercial use | Documented per component; open repository |
| Kaggle session limits | Interrupted training | Checkpointing and resumable training scripts |

## Learning roadmap

| Phase | Core topics |
|---|---|
| 0 | Requirements, modular monolith vs microservices, decision records, threat modelling |
| 1 | HTTP and REST, FastAPI, Pydantic, SQLAlchemy 2, migrations, JWT and refresh rotation, queues with `SKIP LOCKED`, PDF structure |
| 2 | Digital images, color spaces, filtering, thresholding (Otsu, adaptive), morphology, Hough transform, perspective transforms |
| 3 | CNNs, object detection, anchors vs anchor-free, YOLO versions, IoU, NMS, precision/recall, mAP, augmentation, transfer learning |
| 4 | Text detection (DBNet), recognition (CRNN, SVTR), CTC loss and decoding, synthetic data, script identification |
| 5 | Attention, Transformers, ViT encoders, autoregressive decoders, tokenization, beam search, CER/WER, fine-tuning |
| 6 | Information extraction, regular expressions, geometry-based key–value pairing, layout-aware transformers, validation design |
| 7 | Embeddings, vector similarity, HNSW, BM25-style ranking, Reciprocal Rank Fusion, RAG, quantized LLMs, prompt injection |
| 8 | React, TypeScript, data fetching and caching, canvas overlays, accessibility |
| 9 | ONNX graph export, quantization types, profiling, Docker, CI/CD, TensorRT and Jetson concepts |
| 10 | Reading papers, reproducing experiments, reporting differences honestly |

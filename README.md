# DocuVision AI

Intelligent document understanding platform for **English, Hindi and Gujarati** documents —
printed and handwritten. It detects document layout, recognizes text, extracts and validates
structured fields, and answers questions grounded in the uploaded documents.

> **Status: Phase 0 — architecture and planning.** No application code exists yet.
> This README describes the planned system; sections are updated as each phase is
> implemented. Nothing below is claimed as working until its phase is complete.

## What it will do

- Upload PDF, PNG and JPG documents (multi-page), track processing, review results.
- Use the embedded text of born-digital PDFs directly; run OCR only on scanned pages.
- Clean up scans: orientation, deskew, denoising, binarization, perspective correction.
- Detect layout regions (titles, paragraphs, tables, figures, form fields, handwriting,
  signatures, stamps) with a custom-trained YOLO model.
- Identify the script of each text region (Latin, Devanagari, Gujarati) and route it to the
  right recognizer.
- Recognize printed text and handwriting in all three scripts.
- Classify documents (invoice, receipt, form, generic), extract fields, normalize them
  (including Gujarati and Devanagari digits) and validate them with explicit rules.
- Search documents with hybrid keyword + semantic search.
- Answer questions about documents with a local LLM, with citations back to the page region.

## Planned stack

| Area | Choice |
|---|---|
| Backend | Python 3.12, FastAPI, Pydantic v2, SQLAlchemy 2, Alembic |
| Database | PostgreSQL 18 + pgvector (also full-text search and the job queue) |
| Inference | ONNX Runtime on CPU |
| Vision / OCR | OpenCV, YOLO (Ultralytics), PP-OCRv5 via RapidOCR, TrOCR, CRNN-CTC |
| Search / Q&A | multilingual-e5 embeddings, pgvector, local LLM via Ollama |
| Frontend | React, TypeScript, Vite, TanStack Query |
| Training | PyTorch on Kaggle / Colab GPUs, exported to ONNX |
| Quality | pytest, Ruff, mypy (strict), Vitest, Playwright, GitHub Actions |

## Repository layout

```
backend/    API and worker (production code)
frontend/   React dashboard
ml/         Data preparation, training, evaluation, ONNX export
models/     Model cards (weights are not committed)
docs/       Architecture, decisions, datasets, models, API, security, deployment, learning notes
```

Folders are created when the phase that needs them starts.

## Documentation

- [Architecture](docs/architecture.md)
- [Decision records](docs/decisions/)
- [Datasets](docs/datasets.md)
- [Models](docs/models.md)
- [Database design](docs/database.md)
- [API design](docs/api.md)
- [Security](docs/security.md)
- [Testing strategy](docs/testing.md)
- [Deployment](docs/deployment.md)
- [Roadmap](docs/roadmap.md)
- [Learning notes](docs/learning/)

## Development environment

Developed natively on Windows 10 (Intel i3-10100F, 16 GB RAM, no usable GPU). All
inference is designed to run on CPU; model training runs on free cloud GPUs. The project is
Docker-ready: Dockerfiles and Compose are built and tested in CI.

Setup instructions will be added in Phase 1.

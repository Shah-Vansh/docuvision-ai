# DocuVision AI

Intelligent document understanding platform for **English, Hindi and Gujarati** documents —
printed and handwritten. It detects document layout, recognizes text, extracts and validates
structured fields, and answers questions grounded in the uploaded documents.

>  **Status: Phase 1 complete — walking skeleton.** You can sign in, upload a PDF or image,
> and see the extracted text with line boxes over each page. Born-digital pages use their
> text layer; scanned pages go through baseline OCR (RapidOCR). Layout detection, Indic
> OCR, handwriting, fields, search and Q&A arrive in later phases (see the
> [roadmap](docs/roadmap.md)); nothing below is claimed as working until its phase is done.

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

Folders inside `ml/` and `models/` fill up as the phases that need them start.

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

### Prerequisites

- [uv](https://docs.astral.sh/uv/) (installs Python 3.12 for the project)
- PostgreSQL 18 with the `vector`, `pg_trgm` and `citext` extensions available
- Node.js 22 or newer (frontend)

### Database (one-time, as the `postgres` superuser)

```sql
CREATE ROLE docuvision LOGIN PASSWORD '<choose-a-password>';
CREATE DATABASE docuvision OWNER docuvision;
CREATE DATABASE docuvision_test OWNER docuvision;
-- run the next three lines in BOTH databases (\c docuvision, then \c docuvision_test)
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE EXTENSION IF NOT EXISTS citext;
```

### Configuration

One `.env` file in the repository root configures the backend, worker and frontend:

```bash
cp .env.example .env          # then set the database password and JWT_SECRET in .env
```

Generate a JWT secret with `python -c "import secrets; print(secrets.token_urlsafe(48))"`.
The API refuses to start if it is missing or shorter than 32 characters.

Only `VITE_`-prefixed variables reach the browser bundle; secrets never use that prefix.
In containers and production the same names are set as real environment variables.

### Backend

```bash
cd backend
uv sync                       # creates .venv with Python 3.12 and all dependencies
uv run alembic upgrade head   # create or update the database schema
uv run python -m docuvision.inference.fetch   # download model weights (checked against models/*/card.yaml)
uv run pytest                 # tests (integration tests need TEST_DATABASE_URL)
uv run uvicorn docuvision.main:create_app --factory --reload   # API
uv run python -m docuvision.worker                             # worker (second terminal)
```

API docs: http://localhost:8000/api/v1/docs

The API accepts uploads; the worker processes them. Run both. Start more workers to
process several documents in parallel. `uv run pytest -m "not models"` skips the tests that
load real OCR models.

Schema changes: edit the models, then generate and review a migration:

```bash
uv run alembic revision --autogenerate -m "describe the change"
uv run alembic upgrade head
```

### Frontend

```bash
cd frontend
npm install
npm run dev                   # http://localhost:5173 (API URL from VITE_API_BASE_URL in .env)
npm test                      # unit and component tests (Vitest)
npm run lint && npm run typecheck && npm run build
```

Run the API and the worker as well, then open http://localhost:5173 and create an account.

### ML scripts

`ml/` is a separate uv project for data preparation, training, evaluation and ONNX export;
the backend never imports it. Gated datasets need `HF_TOKEN` in the root `.env`.

```bash
cd ml
uv sync
uv run pytest
uv run python -m data_prep.indicdlp_subset --inspect      # show the dataset schema
uv run python -m data_prep.indicdlp_subset --dry-run      # count Hindi/Gujarati pages
uv run python -m data_prep.indicdlp_subset --out D:/Dataset_project/indicdlp-hi-gu
```

### Quality checks

```bash
cd backend
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
uv run pre-commit install --config ../.pre-commit-config.yaml   # once: run checks on every commit
```

GitHub Actions runs the same checks on every push to `main`: pre-commit hooks, backend
tests against a PostgreSQL service with a coverage floor, migration drift check, frontend
lint/typecheck/tests/build, ml lint and tests, and a secret scan over the full history.
Dependabot proposes dependency updates weekly.

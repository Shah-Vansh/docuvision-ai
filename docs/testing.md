# Testing strategy

Status: **approved strategy (Phase 0)**; conventions updated as implemented in Phase 1.

Testing is part of every phase: each feature lands with its tests, and a failing test is never
skipped silently. Every bug fix includes a test that reproduces the bug.

## Test layers

| Layer | Tools | Scope | Runs in CI |
|---|---|---|---|
| Unit | pytest | Pure logic: preprocessing math, normalizers (dates, amounts, Gujarati/Devanagari digits), validators, chunking, reading order, RRF fusion | Yes |
| Integration | pytest + PostgreSQL (pgvector) | Repositories, migrations, job queue under concurrency (two workers never claim the same job), retries, crash recovery | Yes |
| API | pytest + httpx | Auth flows, token rotation, cross-user access, error envelope, upload limits, pagination | Yes |
| Pipeline | pytest + fixture documents | End-to-end pipeline with lightweight fake models in CI; real models locally (`@pytest.mark.models`) | Fakes in CI |
| Regression | Golden outputs | Known documents produce expected text/fields within tolerances | Locally before merge |
| Model evaluation | `ml/evaluation` | mAP, CER/WER, field F1, Q&A accuracy on held-out data; reports committed | Manual |
| Frontend | Vitest + React Testing Library | Components, API client, auth handling | Yes |
| End-to-end | Playwright | Login → upload → results → correct field → search → ask | Locally before each phase release |
| Performance | Benchmark script | Latency and peak memory per stage on the development machine | Manual |

## Edge-case fixtures

Small, safe-to-commit files in `backend/tests/fixtures/`:

- empty file; zero-page and corrupted PDFs
- unsupported type renamed to `.pdf`; oversized file (generated at test time)
- rotated page (90/180/270), skewed scan, low-contrast scan, blank page
- multi-page mixed document; born-digital PDF with text layer; scanned PDF with garbage text
  layer
- handwriting in each script; mixed-script page
- invoice with missing fields; totals that do not add up; Gujarati and Devanagari digits in
  amounts and dates

## Data rules for evaluation

- Test splits are never used in training or tuning.
- Our own annotated test set is never used for training.
- Every reported metric states dataset, split, model version and hardware.

## Quality gates (CI)

- Ruff (lint + format check), mypy strict, TypeScript `strict`, oxlint.
- pytest with a PostgreSQL service container; `alembic check` fails if the models and
  migrations drift apart; coverage must stay at or above 85% (`fail_under`).
- Frontend tests and production build.
- ml script lint and tests.
- Secret scan (gitleaks) over the full git history.

## Conventions

- Tests mirror module names (`tests/unit/extraction/test_normalize.py`).
- Each test sets up its own data; database tests start from empty tables (`TRUNCATE ...
  CASCADE` before each test). A rolled-back outer transaction was not used because the code
  under test commits its own transactions and the job-queue tests need several connections.
- Tests that load real OCR models are marked `models` and skipped in CI
  (`pytest -m "not models"`).
- No network access in unit tests; external services are faked behind their interfaces.

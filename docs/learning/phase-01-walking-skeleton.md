# Phase 1 — Walking skeleton

Phase 1 built a thin system that works end to end: sign in, upload a PDF or image, a
background worker extracts the text, and the browser shows each page with line boxes. Every
later phase replaces or improves one stage of this skeleton.

For each topic: what we used, how it works, the versions, the alternatives we did not
choose, the benefits, common mistakes and interview questions.

---

## Versions used

| Area | Package | Version line |
|---|---|---|
| Runtime | Python | 3.12 |
| Packaging | uv | 0.13 |
| Web framework | FastAPI (Starlette underneath) | 0.165 |
| Validation and settings | Pydantic, pydantic-settings | 2.14, 2.16 |
| Database access | SQLAlchemy (async) + asyncpg | 2.1, 0.32 |
| Migrations | Alembic | 1.20 |
| Database | PostgreSQL | 18 (uuidv7, citext, JSONB) |
| Tokens | PyJWT | 2.15 |
| Password hashing | argon2-cffi | 25.1 |
| PDF | pypdfium2 (PDFium, the Chrome PDF engine) | 5.15 |
| Images | Pillow | 13.0 |
| OCR | RapidOCR + ONNX Runtime (PP-OCR models) | 3.10, 1.32 |
| Logging | structlog | 26.1 |
| Frontend | React, Vite, TypeScript, react-router, TanStack Query | 19, 8, 7, 7, 5 |
| Frontend tests | Vitest, Testing Library, jsdom | 5 |
| Lint | Ruff, mypy (strict), oxlint | see lock files |
| CI | GitHub Actions, Dependabot, gitleaks | checkout v7, setup-uv v10 |

Exact versions are pinned in `backend/uv.lock`, `ml/uv.lock` and
`frontend/package-lock.json`. Lock files are the source of truth; this table is a guide.

---

## 1. Project tooling: uv, src layout, one `.env`

**What:** `uv` installs Python, creates `.venv`, resolves dependencies and writes `uv.lock`.
The backend uses a *src layout* (`backend/src/docuvision/`). One `.env` file in the
repository root configures backend, worker and frontend.

**How it works:** `uv sync` reads `pyproject.toml` and `uv.lock` and makes `.venv` match the
lock exactly (adding and removing packages). `uv run <cmd>` runs a command inside that
environment, syncing first if needed. With a src layout the package is importable only after
it is installed, so tests run against the installed package, not against whatever folder you
happen to be in.

**Alternatives:** pip + venv + pip-tools (slower, more steps), Poetry (good, slower, its own
lock format), Conda (needed for non-Python binaries, heavy). A flat layout (`docuvision/` at
the top) works but can hide packaging mistakes.

**Benefits:** one fast tool, reproducible installs (`--locked` fails if the lock is stale),
Python version managed for you.

**Common mistakes**
- Installing packages with `pip install` into the uv environment: the next `uv sync` removes
  them. Add them with `uv add`.
- Forgetting to commit `uv.lock`; then CI and teammates get different versions.
- The `uv` executable not being on `PATH` (we hit this on Windows: git hooks could not find
  it until the Python Scripts folder was added to the user `PATH`).

**Interview questions**
- What problem does a lock file solve that version ranges in `pyproject.toml` do not?
- Why do some teams prefer the src layout?

---

## 2. Settings: pydantic-settings and fail-fast configuration

**What:** `core/config.py` defines a `Settings` class. Each field is an environment
variable with a type and a default. The app refuses to start with an invalid value (for
example a `JWT_SECRET` shorter than 32 characters or a database URL that is not asyncpg).

**How it works:** pydantic-settings reads the environment, then the `.env` file, converts the
strings to the declared types and runs validators. Real environment variables win over
`.env`, which is how containers and CI override values.

**Alternatives:** `os.environ` lookups scattered through the code (no types, failures happen
late), python-decouple, dynaconf (more features, more magic).

**Benefits:** one documented place for configuration; wrong config fails at startup, not at
3 a.m. on the first request that needs it.

**Common mistakes**
- Reading settings at import time in many modules, which makes tests hard to configure. We
  pass a `Settings` object into `create_app(settings)` instead.
- Putting secrets in `.env.example` or in `VITE_` variables (those are compiled into the
  public JavaScript bundle).

**Interview questions**
- Why should configuration errors stop the process at startup?
- How do you give tests different settings without editing `.env`?

---

## 3. FastAPI app structure: modular monolith, routers, services, error envelope

**What:** one package with modules (`auth`, `documents`, `jobs`, `pipeline`, `ocr`, `core`).
Each API-facing module has `router.py` (HTTP only), `service.py` (business logic) and
`schemas.py` (Pydantic request and response models). All errors use one JSON envelope:
`{"error": {"code", "message", "details"}}`.

**How it works:** FastAPI builds the request handler from type hints. Dependencies
(`Depends(...)`) provide the database session, the current user and services per request.
Domain errors are subclasses of `AppError`; one exception handler turns them into the
envelope with the right status code and headers (`WWW-Authenticate`, `Retry-After`).

**Alternatives:** Django + DRF (batteries included, sync-first ORM, heavier), Flask (no
validation or async by default), Litestar (similar to FastAPI). Microservices were rejected
in [decision 0001](../decisions/0001-modular-monolith.md).

**Benefits:** automatic OpenAPI docs, request validation for free, routers stay thin and
services are testable without HTTP.

**Common mistakes**
- Business logic inside route functions: hard to reuse from the worker or tests.
- Blocking calls (CPU-heavy work, sync file I/O) inside `async def` handlers freeze every
  other request. We hash passwords and render pages in worker threads.
- Returning ORM objects directly; use response schemas so internal fields never leak.

**Interview questions**
- How does FastAPI's dependency injection work, and how do you override a dependency in tests?
- When should a FastAPI endpoint be `def` and when `async def`?

---

## 4. Database: PostgreSQL 18, async SQLAlchemy 2.1, Alembic

**What:** tables for users, refresh tokens, audit log, documents, pages and jobs. Primary
keys are UUIDv7 generated by PostgreSQL (`uuidv7()`), emails use `citext`, OCR results are
`JSONB`. Alembic migrations create the schema; `alembic check` in CI fails if the models and
migrations disagree.

**How it works:**
- SQLAlchemy 2.x uses typed declarative models (`Mapped[...]`, `mapped_column`) and
  `select()` statements. The async engine uses asyncpg and a connection pool.
- UUIDv7 starts with a timestamp, so new rows land at the end of the index (fewer page
  splits than random UUIDv4) and ids sort roughly by creation time.
- `citext` compares case-insensitively, so `A@x.com` and `a@x.com` are the same user.
- Alembic autogenerate compares the models with the live database and writes a migration
  that you review and edit before running.
- `docuvision/models.py` imports every table module so that the API, worker and Alembic all
  see the full schema (the worker once crashed because a foreign key pointed to a table it
  had never imported).

**Alternatives:** SQLModel (thin layer over SQLAlchemy), Tortoise ORM, raw asyncpg (fast,
no mapping), MySQL or SQLite (no pgvector, weaker JSON and concurrency features for our
needs). See [decision 0002](../decisions/0002-postgresql-pgvector.md).

**Benefits:** one database for data, the job queue, full-text search and later vectors.

**Common mistakes**
- Trusting autogenerate blindly: it misses some changes (server defaults, some constraints)
  and can drop and re-create columns instead of renaming them.
- Lazy loading in async code raises errors; load relationships explicitly.
- Sharing one `AsyncSession` between concurrent tasks.

**Interview questions**
- UUIDv4 vs UUIDv7 vs bigint identity keys: trade-offs?
- How do you deploy a migration that renames a column without downtime?

---

## 5. Authentication: argon2id, JWT access tokens, rotating refresh tokens

**What:**
- Passwords are hashed with **argon2id**.
- Login returns a short-lived **access token** (JWT, HS256, 15 minutes) in the response body.
  The frontend keeps it in memory only.
- A **refresh token** (random, 7 days) is set as an `httpOnly`, `Secure`, `SameSite=Strict`
  cookie limited to `/api/v1/auth`. The database stores only its SHA-256 hash.
- Every refresh **rotates** the token. Reusing an old token revokes the whole token family
  (reuse detection), because it means the token was probably stolen.
- Failed logins are limited per email and IP; auth events go to an audit log.

**How it works:** a JWT is `base64(header).base64(payload).signature`. The server signs with
a secret and checks the signature and `exp` on each request; no database lookup is needed.
That is also why access tokens must be short-lived: they cannot be revoked individually.
The refresh token is the revocable part, so it lives in the database.

**Alternatives:** server-side sessions with a cookie (simple and revocable, needs a session
store), OAuth2/OIDC providers such as Keycloak or Auth0 (best for many apps and SSO, more
moving parts), bcrypt or scrypt instead of argon2id (bcrypt is fine but limited to 72 bytes
and not memory-hard), storing tokens in `localStorage` (readable by any injected script).

**Benefits:** stolen access tokens expire quickly; refresh tokens are invisible to
JavaScript; theft of a refresh token is detected on reuse.

**Common mistakes**
- Long-lived JWTs with no way to revoke them.
- Accepting the `none` algorithm or not pinning the algorithm when decoding.
- Storing refresh tokens in plain text in the database.
- Different error messages for "no such user" and "wrong password" (account enumeration).
- Running argon2 on the event loop: it is deliberately slow and blocks every request.

**Interview questions**
- Why is a refresh token stored in an httpOnly cookie but the access token in memory?
- How does refresh-token rotation detect theft?
- What does `SameSite=Strict` protect against?

---

## 6. File uploads: validating untrusted files

**What:** `POST /api/v1/documents` accepts PDF, PNG and JPEG up to 20 MiB and 50 pages.

**How it works:**
- The **type comes from magic bytes** (`%PDF-`, `\x89PNG`, `\xFF\xD8\xFF`), never from the
  file name or the `Content-Type` header, which the client controls.
- A **body-size middleware** rejects oversized requests early (1 MiB default, 20 MiB plus
  form overhead for uploads), with our JSON error envelope.
- PDFs are opened with PDFium to count pages (encrypted and broken PDFs are rejected);
  Pillow's pixel limit (40 MP) blocks decompression bombs.
- Files are stored under random keys, never the user's file name (no path traversal).
  `LocalStorage` sits behind a `Storage` protocol, so S3 or MinIO can replace it later.
- Lists use **keyset (cursor) pagination**; deletes are soft deletes, and a purge job
  removes the files later.

**Alternatives:** trusting the extension (unsafe), `python-magic`/libmagic (extra native
dependency on Windows), offset pagination (slow on large tables and skips or repeats rows
when data changes between pages), uploading straight to object storage with presigned URLs
(better at scale; needs object storage).

**Common mistakes**
- Reading the whole upload into memory before checking its size.
- Using the uploaded file name as the storage path.
- Forgetting image decompression bombs: a tiny PNG can expand to gigabytes of pixels.

**Interview questions**
- Why is keyset pagination stable when rows are inserted, and offset pagination not?
- List the checks you would apply to an uploaded PDF.

---

## 7. Background jobs: a PostgreSQL queue with `SKIP LOCKED`

**What:** uploading creates a `jobs` row; a separate worker process claims and runs it.

**How it works:**
- **Claim:** `SELECT ... FOR UPDATE SKIP LOCKED LIMIT 1` inside a transaction. Rows locked by
  another worker are skipped, so two workers never take the same job and never wait on each
  other.
- **Heartbeat:** the worker updates `heartbeat_at` every 15 s. A job silent for 300 s
  belongs to a crashed worker and is put back in the queue (`recover_stale`).
- **Retries:** failures retry after `30 s × 2^(attempt-1)`, capped at 15 minutes, up to 3
  attempts; then the job is marked failed.
- **Partial results:** each page's result is saved as soon as it finishes, and the document
  ends as `completed`, `partial` or `failed`.

**Alternatives:** Celery or RQ with Redis (more features, another service to run), Dramatiq,
arq, cloud queues (SQS, Pub/Sub), Postgres-specific libraries such as procrastinate or
pgmq. See [decision 0003](../decisions/0003-postgres-job-queue.md).

**Benefits:** no extra infrastructure; the job and the document change in the same
transaction, so a job can never point to a document that was rolled back.

**Common mistakes**
- Claiming without `SKIP LOCKED`: workers queue up behind each other's locks.
- Holding the claim transaction open during the long job (locks and bloat). We commit the
  claim, then use heartbeats.
- No recovery for crashed workers, so jobs stay "running" forever.
- Retrying errors that can never succeed (missing source file); those fail immediately.

**Interview questions**
- How does `FOR UPDATE SKIP LOCKED` work, and what isolation level does it rely on?
- At-least-once vs exactly-once delivery: what does this queue give you and how do you make
  jobs safe to run twice?

---

## 8. Processing pipeline v0: text layer first, OCR when needed

**What:** each page is rendered to an image at 200 DPI. If the PDF's text layer has at least
10 characters, its text and character boxes are used directly; otherwise the page goes
through **RapidOCR** (PP-OCR detection + recognition models run with ONNX Runtime on CPU).
The script of each line (Latin, Devanagari, Gujarati) is detected from Unicode ranges.

**How it works:**
- PDFium gives text and character boxes in PDF coordinates (points, origin bottom-left).
  Rotated pages need the page's transformation: `bitmap.get_posconv(page).to_bitmap(x, y)`
  converts PDF points to pixel positions on the rendered image, including `/Rotate`.
- PP-OCR uses a DB (differentiable binarization) text detector, a direction classifier and
  a CRNN-style recognizer trained with CTC loss. RapidOCR packages these models as ONNX.
- PDFium is not thread-safe, so every call goes through one lock (`PDFIUM_LOCK`).

**Alternatives:** Tesseract (classic, weaker on complex layouts, good Indic language packs),
EasyOCR (PyTorch, slower on CPU), docTR, PaddleOCR directly (needs PaddlePaddle), cloud OCR
APIs (accurate, but documents leave the machine). PDF: PyMuPDF (AGPL), pdfplumber (pure
Python, slower). See [decisions 0006](../decisions/0006-pdf-rendering-pypdfium2.md) and
[0007](../decisions/0007-printed-ocr.md).

**Benefits:** born-digital PDFs are exact and instant; OCR cost is paid only for scans.

**Common mistakes**
- Running OCR on every page even when a perfect text layer exists.
- Ignoring page rotation when mapping boxes onto images.
- Trusting a garbage text layer (scanned PDFs sometimes contain invisible junk text); the
  minimum-character rule is a first guard, improved in later phases.

**Interview questions**
- What does CTC loss solve in text recognition?
- How would you decide automatically whether a PDF page needs OCR?

---

## 9. Frontend: React, TanStack Query, in-memory access token

**What:** a Vite + React + TypeScript app with three screens: sign in or register, the
document list with upload, and a document page with an SVG overlay of line boxes on the
page image.

**How it works:**
- **API client:** the access token lives in a module variable. On a 401, the client calls
  `/auth/refresh` once (one shared promise, even if many requests fail at the same time),
  then retries the request. On page reload, the app restores the session from the refresh
  cookie.
- **TanStack Query** caches server data by key, refetches when needed and polls every 2 s
  only while a document is still processing (`refetchInterval` as a function).
- **Overlay:** the SVG uses the image's pixel size as its `viewBox`, so the boxes scale with
  the image automatically.
- **Strict TypeScript** with `noUncheckedIndexedAccess`; **oxlint** for linting; **Vitest**
  with Testing Library for tests.

**Alternatives:** Next.js (server rendering we do not need), Redux or Zustand for server
data (TanStack Query is built for it), ESLint (slower; oxlint covers our rules), Jest
(Vitest shares Vite's config and is faster).

**Benefits:** the token is never readable from storage; server state has one source of
truth; polling stops by itself.

**Common mistakes**
- Many parallel refreshes after the access token expires, each rotating the refresh token
  and triggering reuse detection. A single shared refresh promise prevents it.
- Copying server data into `useState` and keeping it in sync by hand.
- Putting secrets in `VITE_` variables.
- Using `<img src>` for authenticated images: the browser cannot send the bearer token, so
  we fetch the image as a blob with the token and use an object URL.

**Interview questions**
- How do you handle token refresh when ten requests get a 401 at the same moment?
- What is the difference between client state and server state?

---

## 10. Testing and coverage

**What:** unit, integration (real PostgreSQL), API (in-process HTTP client) and model tests
(real OCR, marked `models`, skipped in CI). Coverage is measured with pytest-cov and must stay
at or above 85%.

**How it works:**
- Each database test starts from empty tables (`TRUNCATE users CASCADE`), because the code
  under test commits its own transactions and the queue tests need several connections.
- A fake OCR engine makes pipeline tests fast and deterministic.
- Coverage needs `concurrency = ["greenlet", "thread"]`: SQLAlchemy's async layer runs code
  in greenlets, and without this setting those lines were reported as not covered (88% before
  vs 92% after).

**Common mistakes**
- Tests that depend on each other's data or on test order.
- Mocking the database for code whose correctness depends on the database (locking,
  constraints).
- Chasing 100% coverage instead of testing behaviour and edge cases.

**Interview questions**
- When do you use a real database in tests, and when a fake?
- Why might coverage under-report async code?

---

## 11. CI: GitHub Actions, Dependabot, secret scanning

**What:** on every push to `main`, five jobs run in parallel: pre-commit hooks (Ruff, mypy,
file checks), backend tests against a `pgvector/pgvector:pg18` service container with
migration drift check and coverage, frontend lint/typecheck/tests/build, ml lint and tests,
and a gitleaks scan over the full history. Dependabot opens weekly update pull requests for
uv, npm and the actions themselves.

**How it works:** a workflow is YAML: triggers (`on`), jobs, and steps that run commands or
reusable actions. Service containers start before the steps and are reachable on
`localhost`. `concurrency` cancels older runs of the same branch. `permissions: contents:
read` gives the job token the least access it needs.

**Alternatives:** GitLab CI, CircleCI, Jenkins (self-hosted), Renovate instead of Dependabot
(more configurable).

**Common mistakes**
- CI that installs without the lock file (`--locked`, `npm ci`), so it tests different
  versions than you do.
- Default write permissions on the workflow token.
- Scanning only the latest commit for secrets; a secret removed later is still in history.
- `pre-commit run --all-files` ignores untracked files; stage new files first when checking
  locally.

**Interview questions**
- How do you make CI fast? (Caching, parallel jobs, skipping slow model tests.)
- A secret was committed and then deleted in the next commit. Is it safe? What do you do?

---

## 12. Data preparation: filtering a gated dataset without downloading it all

**What:** `ml/data_prep/indicdlp_subset.py` keeps only the Hindi and Gujarati pages of
IndicDLP, a gated layout dataset on Hugging Face stored as large Parquet files.

**How it works:**
- **Parquet** is a columnar format split into row groups. Each column of each row group is
  stored separately, and the file footer says where.
- `HfFileSystem` opens remote files with HTTP range requests, so PyArrow can read the footer
  and then only the page-name column of one row group (kilobytes) instead of the images
  (hundreds of megabytes).
- Page names encode the language (`nv_gu_000112_0.png` is Gujarati). Only row groups that
  contain wanted pages are downloaded in full and filtered.
- Output is written to a temporary file and renamed when complete, so a crash never leaves a
  half-written file that looks finished, and a re-run resumes. A manifest records the
  dataset revision (commit SHA) for reproducibility.
- The `ml/` project is separate from the backend so heavy training libraries never reach
  production.

**Alternatives:** downloading everything and filtering locally (~30 GB+, our disk is
limited), `datasets.load_dataset(..., streaming=True)` (streams every row including images,
so it still transfers everything), DuckDB over `hf://` paths (also uses range reads; one more
dependency).

**Common mistakes**
- Not recording the dataset version, so results cannot be reproduced.
- Writing output in place, leaving corrupt files after an interruption.
- Committing tokens; `HF_TOKEN` lives only in the git-ignored `.env`.

**Interview questions**
- Why is Parquet faster than CSV for reading a few columns of a large table?
- How do you make a long download script safe to interrupt and re-run?

---

## Phase 1 summary

| Built | Key idea |
|---|---|
| Tooling, settings, logging | Reproducible environment, fail-fast config |
| Schema and migrations | UUIDv7 keys, reviewed migrations, drift check in CI |
| Authentication | Short access tokens, rotating hashed refresh tokens with reuse detection |
| Uploads | Validate by content, random storage keys, cursor pagination |
| Job queue and worker | `SKIP LOCKED`, heartbeats, backoff, crash recovery |
| Pipeline v0 | Text layer first, OCR only for scans, boxes mapped through page rotation |
| Frontend | In-memory token, single shared refresh, server state in TanStack Query |
| CI | Locked installs, real database, coverage floor, secret scan |
| Data preparation | Range reads on Parquet, resumable output, versioned manifest |

Next: Phase 2 — image preprocessing (orientation, deskew, denoising, binarization) with its
effect on OCR measured.

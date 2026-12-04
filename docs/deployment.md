# Deployment

Status: **approved strategy (Phase 0)**. Concrete commands are added as each phase
implements them.

## Environments

### Development (native, Windows)

Docker cannot run on the development machine
([decision 0011](decisions/0011-native-development-docker-ready.md)), so everything runs
natively:

| Component | How it runs |
|---|---|
| PostgreSQL 18 + pgvector | Native Windows service |
| Ollama | Native Windows installer |
| API | `uv run` with auto-reload |
| Worker | `uv run` |
| Frontend | Vite dev server |

Configuration comes from `backend/.env` (copied from `.env.example`).

### Full stack (containers)

Defined in `compose.yaml`, built and tested in CI, runnable anywhere Docker is available:

| Service | Image | Notes |
|---|---|---|
| `db` | `pgvector/pgvector` (PostgreSQL 18) | Named volume for data |
| `migrate` | Backend image | One-shot Alembic upgrade, then exits |
| `api` | Backend image | Health check on `/api/v1/health` |
| `worker` | Backend image, worker command | Models mounted read-only |
| `ollama` | `ollama/ollama` | Volume for model files |
| `web` | nginx | Serves the built frontend, proxies `/api` to `api` |

## Docker-readiness rules

- All configuration through environment variables; no OS-specific paths in code.
- Services addressed by URL (`DATABASE_URL`, `OLLAMA_URL`).
- Data locations through `DATA_ROOT`, `STORAGE_ROOT`, `MODELS_ROOT`.
- API and worker are separate entry points.

## Images

- Multi-stage builds: dependencies installed with `uv` in a builder stage, slim runtime stage.
- Non-root user, no secrets in images, health checks defined.
- The backend image contains ONNX Runtime only — no PyTorch.

## CI/CD (GitHub Actions)

| Trigger | Jobs |
|---|---|
| Push to `main` | Lint, type-check, backend tests (PostgreSQL service), frontend tests and build, secret scan |
| Release tag (`v*`) | Build backend and frontend images; run a container smoke test |

## Releases

- Single-developer workflow: commits are pushed directly to `main`; CI runs on every push.
- One tag per completed phase (`v0.1.0` = Phase 1, …) with release notes.

## Backups

- Database: `pg_dump` in custom format; restore with `pg_restore`.
- Files: copy of `STORAGE_ROOT`.
- The restore procedure is tested once and documented here when implemented.

## Optional hosting

Any single VM with Docker Compose and Caddy (automatic HTTPS). No cloud-specific services are
required. Not part of the initial scope.

## Future edge path (documentation only)

ONNX models can be converted to TensorRT engines on NVIDIA Jetson Orin devices with ARM64
images. Not implemented or benchmarked; no claims are made about Jetson performance.

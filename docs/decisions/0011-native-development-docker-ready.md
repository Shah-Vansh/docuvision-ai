# 0011 — Native development, Docker-ready, images built in CI

Status: Accepted

## Context
The development machine's Windows installation lacks the WSL, Virtual Machine Platform and
Hyper-V components (`0x800f080c`), so Docker Desktop cannot run locally. PostgreSQL 18 with
pgvector is installed natively.

## Decision
Develop natively (PostgreSQL, Ollama, API, worker, frontend). Keep the project Docker-ready:
configuration only through environment variables, no OS-specific paths, services addressed
by URL, separate entry points per process. Dockerfiles and `compose.yaml` are maintained and
built/tested by GitHub Actions on Linux.

## Alternatives
- **Repair Windows first (in-place upgrade):** restores Docker support but blocks work;
  can be done later without project changes.
- **Remote Docker host / cloud dev environment:** adds cost and complexity.

## Consequences
- No local container overhead on 16 GB RAM.
- Docker artifacts are verified in CI rather than locally.
- When Docker becomes available, the full stack runs with `docker compose --profile full up`.

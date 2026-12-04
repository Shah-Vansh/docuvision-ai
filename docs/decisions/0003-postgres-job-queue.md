# 0003 — Job queue in PostgreSQL instead of Redis/Celery

Status: Accepted

## Context
Processing a multi-page document takes seconds to minutes, so it must run outside the request.
Jobs must survive restarts, never run twice concurrently, retry on failure, and recover from
worker crashes.

## Decision
A `jobs` table claimed with `SELECT … FOR UPDATE SKIP LOCKED`, with attempts, exponential
backoff (`run_after`), heartbeats and recovery of jobs whose heartbeat expired.

## Alternatives
- **FastAPI `BackgroundTasks`:** in-process and lost on restart; no retries.
- **Celery + Redis / RabbitMQ:** mature, but two extra services and configuration for a
  workload of a few jobs per minute.
- **Dramatiq / RQ / arq:** lighter, still require Redis.

## Consequences
- No extra infrastructure; job state is transactional with document state.
- Throughput is bounded by PostgreSQL, far above this project's needs.
- Queue logic (claim, heartbeat, retry, recovery) is owned code and must be tested,
  including concurrency tests with two workers.

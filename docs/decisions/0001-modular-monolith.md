# 0001 — Modular monolith with API and worker entry points

Status: Accepted

## Context
The system has an HTTP API, a CPU-heavy processing pipeline, search and Q&A. It is built and
maintained by one developer on a 4-core / 16 GB machine.

## Decision
One Python package (`docuvision`) organised into feature modules with explicit dependency
direction, deployed as two processes: `api` (FastAPI) and `worker` (pipeline).

## Alternatives
- **Microservices** (OCR service, layout service, search service): independent scaling, but
  network calls, distributed failures, multiple deployments and duplicated plumbing with no
  measurable benefit at this scale.
- **Single process** (models inside the API): simplest, but long OCR jobs would block request
  handling and a model crash would take the API down.

## Consequences
- Simple local development and deployment; one codebase, one dependency set.
- Heavy work is isolated from the API.
- Module boundaries are enforced by review and import discipline, not by the network.
- If one stage later needs independent scaling, its module can be extracted because the
  boundaries already exist.

# Phase 0 — Architecture and planning

What this phase produced, the concepts behind each decision, the alternatives, common
mistakes and interview questions.

---

## 1. Requirements: functional vs non-functional

**What:** Functional requirements say *what the system does* ("extract the invoice total").
Non-functional requirements say *how well* ("on a 4-core CPU, a scanned page in under 10 s").

**Why it matters:** Most architecture decisions are driven by non-functional requirements.
"Must run on CPU with 16 GB RAM" eliminated GPU-only models, large LLMs and heavy
infrastructure before any code was written.

**Common mistake:** Writing only features and discovering performance, privacy or memory
limits late.

**Interview questions**
- Give an example of a non-functional requirement that changed a design decision.
- How do you make a performance requirement testable?

---

## 2. Modular monolith vs microservices

**What:** A *monolith* is one deployable codebase. A *modular* monolith is split internally
into modules with clear responsibilities and one-way dependencies. *Microservices* split the
system into separately deployed services talking over the network.

**How it works here:** One Python package, two processes — `api` handles HTTP; `worker` runs
the heavy pipeline. They communicate through the database (the job queue), not HTTP.

**Why not microservices:** each service adds deployment, networking, versioning, monitoring
and failure modes. They pay off when separate teams own services or parts must scale
independently. Neither is true here.

**Why not a single process:** a 30-second OCR job inside a request handler blocks users and a
crashing model kills the API.

**Common mistakes**
- Choosing microservices to look impressive.
- A "big ball of mud" monolith with no module boundaries — hard to test and to split later.

**Interview questions**
- When would you split a module out into a service? What evidence would you need?
- How do you enforce module boundaries without a network between them?

---

## 3. One database for many jobs (PostgreSQL + pgvector)

**What:** PostgreSQL is a relational database. JSONB stores nested JSON efficiently and
indexably. `tsvector` provides full-text search. `pg_trgm` provides fuzzy matching by
3-character slices. pgvector stores embedding vectors and finds nearest neighbours with HNSW
indexes.

**Why:** relational data, nested results, keyword search, vector search and a job queue all
fit one well-understood system. Fewer services means fewer things to deploy, back up and keep
consistent.

**Alternatives:** SQLite (single writer), MongoDB (weak for relational data), a separate
vector database (worth it at much larger scale).

**Common mistakes**
- Adding a vector database before measuring whether pgvector is enough.
- Storing large files inside the database instead of storing a path and checksum.

**Interview questions**
- What is HNSW and what trade-off does it make?
- Why store page results as JSONB instead of a row per word?

---

## 4. Background jobs with `SELECT … FOR UPDATE SKIP LOCKED`

**What:** A job queue is a list of work items processed outside the request. `FOR UPDATE`
locks the selected row; `SKIP LOCKED` makes other workers skip rows already locked, so two
workers never take the same job.

**How it works here:** the API inserts a `queued` job. A worker claims one inside a
transaction, marks it `running`, sends periodic heartbeats, and marks it `succeeded` or
`failed`. Failed jobs retry later (backoff). Jobs whose heartbeat stops are re-queued.

**Alternatives:** Celery with Redis/RabbitMQ (more infrastructure), FastAPI background tasks
(lost on restart).

**Common mistakes**
- Non-idempotent jobs: a retry creates duplicate rows.
- No crash recovery: a job stays `running` forever after a worker dies.

**Interview questions**
- What happens if a worker crashes mid-job? How does the system recover?
- Why must job handlers be idempotent?

---

## 5. Training vs inference separation

**What:** *Training* produces a model (needs PyTorch, GPUs, datasets). *Inference* uses the
model to make predictions (needs only a runtime). ONNX is a standard model file format;
ONNX Runtime executes it efficiently on CPU.

**How it works here:** `ml/` trains and exports `model.onnx` plus a model card. The backend
loads the file through a registry that checks its SHA-256 against the card.

**Why:** the production image stays small (no PyTorch), training code can change freely, and
every deployed model is traceable to its data and metrics.

**Common mistakes**
- Different preprocessing in training and inference (the model sees different inputs in
  production) — prevented by recording input specs in the card and parity tests.
- Untracked model files ("which version is deployed?").

**Interview questions**
- What is training/serving skew and how do you prevent it?
- What does a model card contain and who uses it?

---

## 6. Hybrid search and RAG

**What:** *Keyword search* matches exact terms. *Semantic (vector) search* matches meaning
using embeddings — lists of numbers where similar texts are close together. *Hybrid search*
runs both and merges results. *RAG* (retrieval-augmented generation) retrieves relevant
passages and asks an LLM to answer only from them.

**How it works here:** both searches run in PostgreSQL; Reciprocal Rank Fusion merges the
rankings (each result scores `1 / (k + rank)` in each list, scores are summed). The top
chunks go to a local LLM with instructions to cite sources and to say when the answer is not
present.

**Why hybrid:** vector search misses exact identifiers like `INV-2041`; keyword search misses
"total payable" when the question says "bill amount".

**Common mistakes**
- Trusting LLM answers without citations.
- Huge prompts on CPU: the model must read every token before answering.

**Interview questions**
- Why does vector search struggle with invoice numbers?
- How do you detect and handle a hallucinated citation?

---

## 7. Decision records

**What:** short documents recording one decision: context, decision, alternatives,
consequences.

**Why:** months later, the reasoning is still available. A changed decision gets a new record
that supersedes the old one, so history is never rewritten.

**Interview question:** Describe a decision you would revisit and what would trigger it.

---

## 8. Threat modelling (STRIDE)

**What:** a structured way to list what can go wrong: Spoofing, Tampering, Repudiation,
Information disclosure, Denial of service, Elevation of privilege.

**How it applies here:** uploads are the largest attack surface (fake types, decompression
bombs, malicious PDFs); multi-user data needs strict isolation; the LLM can be targeted with
prompt injection inside documents.

**Interview questions**
- Why return 404 instead of 403 for another user's document?
- How do refresh-token rotation and reuse detection limit the damage of a stolen token?

---

## Exercises

1. Draw the pipeline from memory and mark which stages are skipped for a born-digital PDF.
2. Write the SQL (in words) for claiming the next job with `SKIP LOCKED`.
3. For each table in [database.md](../database.md), say which API endpoint reads it.
4. Pick one decision record and argue for its main alternative. What would have to change
   for the alternative to win?

# 0002 — PostgreSQL 18 + pgvector as the only database

Status: Accepted

## Context
Data is relational (users → documents → pages → fields), results are nested and vary by
document type, and the system needs full-text search, vector search, a safe job queue and an
audit log.

## Decision
Use PostgreSQL 18 with the pgvector extension for everything: relational data, JSONB results,
full-text search (`tsvector`, `pg_trgm`), vector search (HNSW), and the job queue.

## Alternatives
- **SQLite:** zero setup, but a single writer conflicts with concurrent API and worker writes,
  and maintaining two database dialects doubles the work.
- **MongoDB:** flexible documents, but the core data is relational and local vector search is
  limited.
- **MySQL:** no mature vector search.
- **PostgreSQL + dedicated vector DB (Qdrant/Chroma):** stronger at very large scale, but adds
  a second service that must be kept in sync; pgvector is sufficient for hundreds of
  thousands of chunks.

## Consequences
- One stateful service; hybrid queries (keyword + vector + per-user filters) run in one SQL
  statement.
- PostgreSQL has no Hindi or Gujarati stemmer: Indic keyword search uses the `simple` text
  search configuration plus trigram matching, with vector search covering paraphrases.
- Tests run against a real PostgreSQL instance, not a substitute.

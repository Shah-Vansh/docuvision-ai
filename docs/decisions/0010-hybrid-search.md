# 0010 — Hybrid keyword + vector search with Reciprocal Rank Fusion

Status: Accepted

## Context
Users search for exact identifiers (invoice numbers, GSTINs, amounts) and for meaning
("electricity bill from March"), across three languages, sometimes asking in English about a
Gujarati document.

## Decision
Run PostgreSQL full-text search (`simple` config) plus trigram matching and pgvector cosine
search with a multilingual embedding model (multilingual-e5-small baseline), restricted to the
user's documents, and merge rankings with Reciprocal Rank Fusion.

## Alternatives
- **Vector only:** misses exact tokens and numbers.
- **Keyword only:** misses paraphrases and cross-language queries.
- **Learned reranker:** better ranking, slow on CPU; added only if benchmarks justify it.
- **External search engine (Elasticsearch/OpenSearch):** another service to run.

## Consequences
- Robust retrieval for both identifiers and meaning in one database.
- Chunks store page and box references so answers can cite exact regions.
- Changing the embedding model requires re-embedding; chunks record which model produced them.

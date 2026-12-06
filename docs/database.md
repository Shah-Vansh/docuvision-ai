# Database design

Status: **approved design (Phase 0)**. Implemented through Alembic migrations starting in
Phase 1; this document is updated if the schema changes.

Database: PostgreSQL 18 with extensions `vector` (pgvector), `pg_trgm` and `citext`.
See [decision 0002](decisions/0002-postgresql-pgvector.md).

## Conventions

- Primary keys: `uuid` generated with `uuidv7()` (time-ordered, index-friendly, not guessable).
- Timestamps: `timestamptz`; `created_at` / `updated_at` on mutable tables.
- Names: `snake_case`, plural table names.
- Child rows cascade on document deletion (`ON DELETE CASCADE`).
- Status and kind columns use `text` with `CHECK` constraints (easier to evolve than enums).

## Storage decisions

- **Page results are JSONB, one row per page** (`pages.result`): regions → lines → words with
  boxes, script, confidence and source. The viewer always reads a whole page, and individual
  words are never queried, so a row per word would add millions of rows without benefit.
- **Queryable data gets its own tables:** fields, validation issues, search chunks.
- **Corrections** are stored on the field (`corrected_value`) with full history in
  `audit_log`.
- **Files are not stored in the database.** Originals and page images live in file storage;
  the database keeps the storage key, size, type and SHA-256.

## Tables

### users
| Column | Type | Notes |
|---|---|---|
| id | uuid PK | |
| email | citext UNIQUE | case-insensitive |
| password_hash | text | argon2id |
| full_name | text | |
| role | text | `user` \| `admin` |
| is_active | boolean | |
| last_login_at | timestamptz | nullable |
| created_at, updated_at | timestamptz | |

### refresh_tokens
| Column | Type | Notes |
|---|---|---|
| id | uuid PK | |
| user_id | uuid FK → users | cascade |
| token_hash | text UNIQUE | SHA-256 of the token; raw token never stored |
| family_id | uuid | rotation family, for reuse detection |
| expires_at | timestamptz | |
| revoked_at | timestamptz | nullable |
| user_agent | text | |
| created_at | timestamptz | |

### documents
| Column | Type | Notes |
|---|---|---|
| id | uuid PK | |
| owner_id | uuid FK → users | |
| original_filename | text | display only |
| content_type | text | detected from content |
| size_bytes | bigint | |
| sha256 | text | duplicate detection |
| storage_key | text | random key, not the filename |
| page_count | integer | |
| status | text | `uploaded`, `queued`, `processing`, `completed`, `partial`, `failed` |
| doc_type | text | `invoice`, `receipt`, `form`, `generic`; nullable until classified |
| doc_type_confidence | real | |
| languages | text[] | e.g. `{en,gu}` |
| pipeline_version | text | which pipeline produced the results |
| error_code | text | nullable |
| processed_at | timestamptz | nullable |
| deleted_at | timestamptz | soft delete |
| created_at, updated_at | timestamptz | |

Indexes: `(owner_id, created_at DESC) WHERE deleted_at IS NULL`; `(owner_id, sha256)`.

### pages
| Column | Type | Notes |
|---|---|---|
| id | uuid PK | |
| document_id | uuid FK → documents | cascade |
| page_number | integer | 1-based |
| width, height | integer | pixels of the processed image |
| dpi | integer | |
| rotation_applied | smallint | 0/90/180/270 |
| skew_angle | real | degrees |
| has_text_layer | boolean | born-digital page |
| image_key | text | processed page image in storage |
| status | text | `pending`, `completed`, `failed` |
| error_code | text | nullable |
| timings | jsonb | milliseconds per stage |
| result | jsonb | regions ▸ lines ▸ words |

Unique: `(document_id, page_number)`.

### jobs
| Column | Type | Notes |
|---|---|---|
| id | uuid PK | |
| document_id | uuid FK → documents | cascade |
| kind | text | `process_document`, `reindex`, `purge` |
| status | text | `queued`, `running`, `succeeded`, `failed` |
| attempts / max_attempts | integer | |
| run_after | timestamptz | backoff scheduling |
| locked_by | text | worker identifier |
| locked_at, heartbeat_at | timestamptz | crash recovery |
| last_error | text | sanitized; no document content |
| created_at, finished_at | timestamptz | |

Index: `(run_after) WHERE status = 'queued'`.

### extracted_fields
| Column | Type | Notes |
|---|---|---|
| id | uuid PK | |
| document_id | uuid FK → documents | cascade |
| name | text | `invoice_number`, `invoice_date`, `total_amount`, `gstin`, … |
| value_raw | text | as recognized |
| value_normalized | text | canonical form (ISO date, decimal amount, ASCII digits) |
| value_type | text | `text`, `date`, `amount`, `id` |
| currency | text | nullable |
| confidence | real | |
| page_number | integer | |
| bbox | jsonb | `[x0, y0, x1, y1]` |
| source | text | `rule`, `llm`, `manual` |
| status | text | `ok`, `needs_review`, `invalid` |
| corrected_value | text | nullable |
| corrected_by | uuid FK → users | nullable |
| corrected_at | timestamptz | nullable |

Indexes: `(document_id)`; `(name, value_normalized)`.

### validation_issues
| Column | Type | Notes |
|---|---|---|
| id | uuid PK | |
| document_id | uuid FK → documents | cascade |
| field_id | uuid FK → extracted_fields | nullable, cascade |
| rule_code | text | e.g. `TOTAL_MISMATCH`, `INVALID_DATE`, `MISSING_REQUIRED` |
| severity | text | `error`, `warning` |
| message | text | |
| created_at | timestamptz | |

### chunks
| Column | Type | Notes |
|---|---|---|
| id | uuid PK | |
| document_id | uuid FK → documents | cascade |
| owner_id | uuid | denormalized for filtered search |
| page_number | integer | |
| bboxes | jsonb | regions covered by the chunk |
| text | text | |
| language | text | |
| tsv | tsvector | generated from `text` (`simple` configuration) |
| embedding | vector(384) | dimension follows the embedding model |
| embedding_model | text | which model produced the vector |
| created_at | timestamptz | |

Indexes: HNSW on `embedding` (`vector_cosine_ops`); GIN on `tsv`; GIN trigram on `text`;
B-tree on `owner_id`.

### qa_queries
| Column | Type | Notes |
|---|---|---|
| id | uuid PK | |
| user_id | uuid FK → users | cascade |
| question | text | |
| answer | text | |
| citations | jsonb | chunk IDs with document/page/box |
| model | text | LLM identifier |
| retrieval_ms, generation_ms | integer | |
| created_at | timestamptz | |

### audit_log
Append-only.

| Column | Type | Notes |
|---|---|---|
| id | uuid PK | |
| user_id | uuid | nullable for system actions |
| action | text | `auth.login`, `document.upload`, `field.correct`, `document.delete`, … |
| entity_type | text | |
| entity_id | uuid | |
| metadata | jsonb | IDs; old/new values only for field corrections; never document text |
| ip | inet | |
| created_at | timestamptz | |

## Relationships

```
users ─┬─< documents ─┬─< pages
       │              ├─< jobs
       │              ├─< extracted_fields ─< validation_issues
       │              └─< chunks
       ├─< refresh_tokens
       ├─< qa_queries
       └─< audit_log
```

## Page result shape (`pages.result`)

```json
{
  "regions": [
    {
      "id": "r1",
      "label": "paragraph",
      "bbox": [120, 340, 980, 610],
      "confidence": 0.93,
      "script": "gujarati",
      "kind": "printed",
      "reading_order": 3,
      "lines": [
        {
          "text": "…",
          "bbox": [120, 340, 975, 372],
          "confidence": 0.88,
          "source": "printed_ocr",
          "words": [{"text": "…", "bbox": [120, 340, 210, 372], "confidence": 0.91}]
        }
      ]
    }
  ],
  "preprocessing": {"steps": ["deskew"], "deskew_angle": -1.8},
  "tables": [{"region_id": "r7", "rows": 5, "cols": 4, "cells": []}]
}
```

`preprocessing` lists the clean-up steps applied before OCR (absent for text-layer pages).
Boxes refer to the stored page image, which is the straightened one when the page was
deskewed.

The exact schema is defined as Pydantic models in `pipeline/` and versioned with
`pipeline_version`.

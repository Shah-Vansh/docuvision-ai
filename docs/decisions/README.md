# Decision records

Each record captures one significant technical decision: the context, the decision, the
alternatives considered and the consequences. Records are immutable once accepted; a changed
decision gets a new record that supersedes the old one.

| # | Decision | Status |
|---|---|---|
| [0001](0001-modular-monolith.md) | Modular monolith with API and worker entry points | Accepted |
| [0002](0002-postgresql-pgvector.md) | PostgreSQL 18 + pgvector as the only database | Accepted |
| [0003](0003-postgres-job-queue.md) | Job queue in PostgreSQL (`SKIP LOCKED`) instead of Redis/Celery | Accepted |
| [0004](0004-local-llm-ollama.md) | Local LLM through Ollama behind a provider interface | Accepted |
| [0005](0005-onnx-runtime-cpu-inference.md) | ONNX Runtime CPU inference; training separated in `ml/` | Accepted |
| [0006](0006-pdf-rendering-pypdfium2.md) | pypdfium2 for PDF rendering and text-layer extraction | Accepted |
| [0007](0007-printed-ocr.md) | PP-OCRv5 via RapidOCR, with a Gujarati recognizer benchmark | Accepted |
| [0008](0008-layout-detection-yolo.md) | Custom YOLO layout model initialised from IndicDLP | Accepted |
| [0009](0009-handwriting-recognition.md) | TrOCR for English handwriting, CRNN-CTC for Hindi/Gujarati | Accepted |
| [0010](0010-hybrid-search.md) | Hybrid keyword + vector search with Reciprocal Rank Fusion | Accepted |
| [0011](0011-native-development-docker-ready.md) | Native development, Docker-ready, images built in CI | Accepted |
| [0012](0012-rule-first-field-extraction.md) | Rule-first field extraction; LLM output always validated | Accepted |

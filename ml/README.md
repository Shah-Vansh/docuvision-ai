# ml

Data preparation, training, evaluation and ONNX export. A separate uv project: its heavy
dependencies are never installed with the backend, and production code never imports it.
Models leave this folder only as an ONNX file plus a model card in `models/`.

| Folder | Contents |
|---|---|
| `data_prep/` | Scripts that download, filter and convert datasets into `DATA_ROOT` |
| `training/` | Training scripts (run on Kaggle / Colab GPUs) |
| `evaluation/` | Metric scripts and reports |
| `export/` | ONNX export and model-card generation |
| `tests/` | Tests for the scripts (small local files, no network) |

```bash
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

## IndicDLP Hindi/Gujarati subset

IndicDLP is gated on Hugging Face: accept its terms with your account, create a read token
and put it in the root `.env` as `HF_TOKEN=`. Then:

```bash
uv run python -m data_prep.indicdlp_subset --inspect     # schema and sample page names
uv run python -m data_prep.indicdlp_subset --dry-run     # pages and size that would download
uv run python -m data_prep.indicdlp_subset --out D:/Dataset_project/indicdlp-hi-gu
```

Only row groups that contain Hindi or Gujarati pages are downloaded in full; the rest are
skipped after reading their small page-name column. Output keeps the source columns, one
parquet file per source file, plus `manifest.json` with the dataset revision and counts.
Re-running skips finished files, so an interrupted download resumes.

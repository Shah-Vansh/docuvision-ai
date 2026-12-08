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

## Layout dataset (Phase 3)

Class set and label mappings: `data_prep/layout_classes.py`.

```bash
# Official DocLayNet boxes (96 MB of COCO JSON, no images) -> DATA_ROOT/doclaynet-coco
uv run python -m data_prep.doclaynet_coco --list
uv run python -m data_prep.doclaynet_coco --out D:/Dataset_project/doclaynet-coco
# DocLayNet-base images + official boxes -> YOLO format in DATA_ROOT/processed/layout/doclaynet
uv run python -m data_prep.doclaynet_yolo
```

The output has `images/<split>/`, `labels/<split>/`, `data.yaml` (Ultralytics) and
`manifest.json` (source checksums, page and box counts per class).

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

## Preprocessing benchmark (Phase 2)

Measures what each preprocessing step does to OCR, how well page orientation is found in
English, Hindi and Gujarati, and how often the perspective step fires. Needs SROIE, FUNSD
and the Mozhi Hindi/Gujarati archives under `DATA_ROOT`, and the orientation model
(`python -m docuvision.inference.fetch` from `backend/`).

```bash
uv run python -m evaluation.preprocess_benchmark ocr --pages 8
uv run python -m evaluation.preprocess_benchmark orientation --pages 30 --split val   # tuning
uv run python -m evaluation.preprocess_benchmark orientation --pages 30 --split test  # reported
uv run python -m evaluation.preprocess_benchmark perspective --pages 30
uv run python -m evaluation.preprocess_benchmark report
```

Results are appended to `outputs/phase-02/*.jsonl` (git-ignored); an interrupted run resumes
where it stopped. `report` prints the Markdown tables used in
[docs/reports/phase-02-preprocessing.md](../docs/reports/phase-02-preprocessing.md).

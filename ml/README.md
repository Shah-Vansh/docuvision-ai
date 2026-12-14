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
uv run python -m data_prep.indicdlp_subset --dry-run --plan outputs/indicdlp-plan.json
uv run python -m data_prep.indicdlp_subset --min-pages 5 --out D:/Dataset_project/indicdlp-hi-gu
# parquet -> YOLO in our classes -> DATA_ROOT/processed/layout/indicdlp
uv run python -m data_prep.indicdlp_yolo
# one data.yaml over both sources -> DATA_ROOT/processed/layout/data.yaml
uv run python -m data_prep.layout_merge
```

Only row groups that contain Hindi or Gujarati pages are downloaded in full; the rest are
skipped after reading only their page-name column (about 1 KB per row group). A row group
is ~16 MB, so `--min-pages 5` skips groups holding only a few stray pages; the dry run
prints the true download size and `--plan` writes the per-group counts. Output keeps the
source columns, one parquet file per source file, plus `manifest.json` with the dataset
revision and counts. Re-running skips finished files, so an interrupted download resumes.

The label rules (containers unwrapped, page numbers by position) are described in
[docs/models.md](../docs/models.md) and implemented in `data_prep/indicdlp_yolo.py`.

## Layout training (Kaggle)

`training/train_layout.py` is standalone (needs only `ultralytics`). Build the upload
folder (pages shrunk to at most 1280 px as JPEG, labels unchanged, `data.yaml` and the
script included), then upload `DATA_ROOT/kaggle/docuvision-layout` as a **private** Kaggle
dataset named `docuvision-layout`:

```bash
uv run python -m data_prep.layout_kaggle
```

In a Kaggle notebook (GPU, internet on, dataset attached), first copy the dataset to the
notebook's local disk: reading from `/kaggle/input` measured 3-5 MB/s and made the first
label scan take 15 minutes; from local disk it takes 20 seconds.

```python
import glob, os, shutil
from concurrent.futures import ThreadPoolExecutor

SRC = os.path.dirname(glob.glob('/kaggle/input/**/data.yaml', recursive=True)[0])
DATA = '/tmp/docuvision-layout'
files = [os.path.join(d, f) for d, _, fs in os.walk(SRC) for f in fs]
def copy(path):
    target = os.path.join(DATA, os.path.relpath(path, SRC))
    os.makedirs(os.path.dirname(target), exist_ok=True)
    shutil.copyfile(path, target)
with ThreadPoolExecutor(32) as pool:
    list(pool.map(copy, files))
```

```bash
pip install -q ultralytics==8.4.230
python {DATA}/train_layout.py --data {DATA} --out /kaggle/working/layout
```

It trains YOLO26s at 1024 px without flips or rotation, stops after 10 hours (Kaggle ends
runs at 12), evaluates `best.pt` on the test split (merged and per source), exports ONNX
and writes `report.json`. To test and export weights that are already trained, attach the
earlier run's output and add `--weights <path to best.pt>`.

## Layout evaluation on CPU (Phase 3)

Scores the shipped ONNX model with the backend's own decoding, chooses the backend's
score threshold and NMS overlap on validation pages, and reports on the test split:

```bash
uv run python -m evaluation.layout_eval predict --split val --pages 400
uv run python -m evaluation.layout_eval predict --split test
uv run python -m evaluation.layout_eval tune
uv run python -m evaluation.layout_eval score
```

Predictions are stored per page under `outputs/phase-03/predictions/` (resumable); `score`
writes `outputs/phase-03/layout-test.json`. Results:
[docs/reports/phase-03-layout.md](../docs/reports/phase-03-layout.md).

**IndicDLP baseline.** IndicDLP's DocLayout-YOLO model (`doclayout_yolo_indicdlp.pt` from
the gated `IndicDLP/IndicDLP-model` repository on Hugging Face; accept its terms first) is
run on the same IndicDLP test pages and scored the same way. Its package is not an ml
dependency, so prediction runs in a throwaway environment outside the repository:

```bash
uv venv baseline-env
uv pip install --python baseline-env doclayout-yolo huggingface_hub torch --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
baseline-env/Scripts/python evaluation/indicdlp_baseline_predict.py doclayout_yolo_indicdlp.pt "$DATA_ROOT/kaggle/docuvision-layout/indicdlp/images/test" baseline-out/indicdlp
uv run python -m evaluation.layout_baseline baseline-out/indicdlp   # writes outputs/phase-03/baseline-test.json
```

About 7 s per page on the development CPU (4 hours for the 2,064 pages; resumable). The
YOLOv10x file in that repository is truncated and cannot be loaded.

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

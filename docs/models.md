# Models

Status: **selection approved (Phase 0)**. Benchmarked so far: page orientation (Phase 2).
Results sections are filled only with measured numbers, stating dataset, split and hardware.

## Principles

- All production inference runs on CPU through ONNX Runtime
  ([decision 0005](decisions/0005-onnx-runtime-cpu-inference.md)).
- Models load lazily in the worker; ONNX Runtime threads are capped to the available cores.
- Every model ships with a **model card** (`models/<name>/card.yaml`): version, task, input
  size, classes or character set, training data, metrics, export details and SHA-256.
- Training runs on Kaggle/Colab GPUs from scripts in `ml/training/`; evaluation scripts in
  `ml/evaluation/` produce the reported metrics.

## Stage-by-stage selection

| Stage | Production choice | Trained by us | Alternatives considered |
|---|---|---|---|
| PDF input | pypdfium2 text layer + rendering | — | PyMuPDF (AGPL), pdf2image (Poppler) |
| Orientation | PP-LCNet document orientation classifier (ONNX) + Devanagari headline check for 0 vs 180; headline check to be limited to Devanagari pages once script identification exists | — | Tesseract OSD (weak on Indic scripts), text-line 0/180 classifier (inverted on Hindi in our test) |
| Preprocessing | OpenCV: perspective, deskew (projection profile), denoise, CLAHE, binarize (Sauvola/Otsu/adaptive) | — | UVDoc dewarping (optional later) |
| Layout | Small YOLO (latest Ultralytics), our class set | ✅ | IndicDLP YOLOv10x (baseline/teacher), DocLayout-YOLO, PP-DocLayout, RT-DETR/D-FINE, LayoutLMv3 |
| Script identification | MobileNetV3-small classifier: Latin / Devanagari / Gujarati | ✅ | Unicode-based detection after OCR (circular) |
| Text detection | PP-OCRv5 detection (DBNet) via RapidOCR | — | CRAFT, EAST |
| Printed recognition — English | PP-OCRv5 Latin | — | Tesseract, docTR, TrOCR-printed |
| Printed recognition — Hindi | PP-OCRv5 Devanagari | Fine-tune if benchmark warrants | Tesseract `hin` |
| Printed recognition — Gujarati | Winner of benchmark: Tesseract `guj` / IIIT Mozhi model / our fine-tuned recognizer | ✅ (candidate) | Surya (license, CPU cost), EasyOCR (no Gujarati) |
| Handwriting segmentation | Text detector fine-tuned on synthetic handwritten pages | ✅ | Projection profiles (baseline), YOLO word detector |
| Handwriting — English | TrOCR-small (handwritten), fine-tuned on IAM | ✅ | TrOCR-base (slower), CRNN |
| Handwriting — Hindi, Gujarati | CRNN-CTC (CNN + BiLSTM + CTC) | ✅ | PARSeq/SVTR (stretch), TrOCR with multilingual decoder (stretch) |
| Tables | SLANet-plus via RapidTable (ONNX) | — | Table Transformer (heavier) |
| Document type | Rules + layout features + TF-IDF / logistic regression | ✅ (light) | Deep classifier on RVL-CDIP |
| Field extraction | Rules + regex + layout geometry; LLM-assisted, always validated | — | LiLT (stretch), LayoutLMv3 (non-commercial), Donut |
| Embeddings | multilingual-e5-small (384-d) baseline | — | BGE-M3, L3Cube IndicSBERT (benchmarked) |
| LLM | Small 4-bit instruct model via Ollama, chosen by benchmark | — | Qwen, Gemma, Llama families; Indic-tuned models |

## Layout class set (fixed in Phase 3)

| Id | Class | DocLayNet label |
|---|---|---|
| 0 | `title` | Title |
| 1 | `section-heading` | Section-header |
| 2 | `paragraph` | Text |
| 3 | `list-item` | List-item |
| 4 | `table` | Table |
| 5 | `figure` | Picture |
| 6 | `caption` | Caption |
| 7 | `header` | Page-header |
| 8 | `footer` | Page-footer |
| 9 | `footnote` | Footnote |
| 10 | `formula` | Formula |

Defined in `ml/data_prep/layout_classes.py`; the ids are a contract with the exported model.
Changes from the Phase 0 proposal:

- **No `page-number` class.** DocLayNet labels page numbers as part of page headers and
  footers; a separate class would contradict half of the training data.
- **`list-item` instead of `list`**, matching how DocLayNet annotates lists.
- **No `form-field`, `handwriting`, `signature`, `stamp`.** Neither training dataset
  annotates them. Handwritten regions come from the Phase 5 segmentation model; the others
  wait until annotated examples exist.

## Evaluation plan

| Model | Metric | Evaluation data |
|---|---|---|
| Layout | mAP50, mAP50-95, per-class precision/recall | DocLayNet-base test, IndicDLP Hindi/Gujarati test, own test set |
| Script ID | Accuracy, confusion matrix | Held-out lines from Mozhi, IAM, IIIT sets |
| Printed recognition | CER, WER | Mozhi-Hindi/Gujarati test; SROIE/FUNSD text |
| Handwriting | CER, WER | IAM-line test; IIIT Hindi/Gujarati test |
| Field extraction | Field-level precision/recall/F1, exact match | SROIE, CORD, FUNSD, own test set |
| Q&A | Answer accuracy, correct "not found", citation validity, latency | Own Q&A set |
| Runtime | Latency per stage, peak memory, throughput | Development machine (i3-10100F, 16 GB) |

## Memory budget (planned)

| Process | Estimated RAM |
|---|---|
| Worker: vision/OCR models (lazy) | ~1–1.5 GB |
| Worker: embedding model | ~0.5 GB |
| Ollama with a 3–4B model | ~2.5–3 GB |
| PostgreSQL + API + frontend dev server | ~1 GB |
| Total | ~5–6 GB |

Estimates are replaced with measurements in Phase 9.

## Results

### Page orientation (Phase 2)

PP-LCNet x1.0 doc_ori (pinned in `models/doc-orientation/card.yaml`) plus the headline check.
Test pages: 30 English (SROIE + FUNSD), 30 Hindi and 30 Gujarati (Mozhi test split, word
images laid out into pages), each shown at 0/90/180/270 with a random ±2° tilt. Thresholds
were tuned on the validation split. CPU: i3-10100F, under heavy background load.

| Language | Model alone | Model + headline check |
|---|---|---|
| English | 99.2% | 95.8% |
| Hindi | 91.7% | 97.5% |
| Gujarati | 85.8% | 95.8% |

Median time per page: ~0.7 s (model ~50-250 ms; the rest is levelling for the headline
check). Details, errors and the tuning history:
[reports/phase-02-preprocessing.md](reports/phase-02-preprocessing.md).

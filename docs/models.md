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
| Layout | YOLO26s trained on DocLayNet + IndicDLP Hindi/Gujarati, 11 classes (ONNX, `models/layout/card.yaml`); XY-cut reading order | ✅ | IndicDLP DocLayout-YOLO (baseline, measured), IndicDLP YOLOv10x, PP-DocLayout, RT-DETR/D-FINE, LayoutLMv3 |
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

| Id | Class | DocLayNet label | IndicDLP labels |
|---|---|---|---|
| 0 | `title` | Title | chapter-title, headline |
| 1 | `section-heading` | Section-header | section-title, sub-/subsub-section-title, sub-/subsub-headline |
| 2 | `paragraph` | Text | paragraph, answer, author, contact-info, dateline, jumpline, quote, reference, website-link, sidebar |
| 3 | `list-item` | List-item | first/second/third-level-question, options, all ordered/unordered list levels |
| 4 | `table` | Table | table |
| 5 | `figure` | Picture | figure, advertisement |
| 6 | `caption` | Caption | figure-caption, table-caption |
| 7 | `header` | Page-header | header; page-number, folio, flag in the top half |
| 8 | `footer` | Page-footer | footer; page-number, folio, flag in the bottom half |
| 9 | `footnote` | Footnote | footnote |
| 10 | `formula` | Formula | formula |
| — | dropped | — | placeholder-text (form blanks), index, table-of-contents |

IndicDLP rules, from measuring how its boxes nest on the Hindi/Gujarati subset (8 training
files, 72K boxes):

- **Containers are unwrapped.** 96% of IndicDLP `header` and 95% of `footer` boxes are bands
  around the page number, folio and running title; lists and top-level questions often
  enclose sub-lists, sub-questions and options. A header, footer, list, question, sidebar or
  advertisement box that holds other kept boxes is dropped and its contents kept. Text
  inside a header/footer band becomes `header`/`footer`, as DocLayNet labels it; footnotes,
  figures (logos), tables and formulas there keep their own class. (A first version turned
  footnotes in footer bands into `footer` and kept only 74 of ~2,300 training footnotes;
  the class counts caught it.)
- **Lists stay whole.** IndicDLP draws one box per list (median 17% of the page) with no
  item boxes inside, while DocLayNet draws one per item. Both map to `list-item`; the
  mismatch is reported per source in the Phase 3 evaluation. Exam questions and option rows
  are one box per item and match DocLayNet well.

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

### Layout (Phase 3)

YOLO26s (`models/layout/card.yaml`), test splits never used for training or tuning.
"Single label" is what the backend returns (one class per box); "multi-label" is
Ultralytics' validation protocol, the one published YOLO numbers use.

| Test pages | mAP50-95 single label | mAP50-95 multi-label | F1 at the backend threshold |
|---|---|---|---|
| DocLayNet (499) | 0.674 | 0.711 | 0.853 |
| IndicDLP Hindi + Gujarati (2,064) | 0.491 | 0.596 | 0.768 |
| Baseline: IndicDLP DocLayout-YOLO, same 2,064 pages | 0.575 | 0.595 | 0.827 |

The baseline (IndicDLP's own model, 20.0M parameters, 7.36 s per page) finds regions as
well as ours but chooses the single class better; its YOLOv10x file on Hugging Face is
truncated, so DocLayout-YOLO is the published model compared. Median 1.17 s per page on
the development CPU. Weakest on Hindi/Gujarati pages: title vs
section-heading confusion, captions and formulas. Details, per-class scores and the
threshold study: [reports/phase-03-layout.md](reports/phase-03-layout.md).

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

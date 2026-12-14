# Phase 3 report: layout detection

Questions answered here:

1. How well does our layout model find regions on English (DocLayNet) and Hindi/Gujarati
   (IndicDLP) pages it has never seen?
2. Does the shipped model (ONNX on CPU, with the backend's own post-processing) score what
   the training run reported?
3. Which score threshold and overlap setting should the backend use?
4. How fast is it on the development machine?
5. How does it compare with IndicDLP's published model?

Short answer: it finds Hindi/Gujarati regions as well as IndicDLP's DocLayout-YOLO
(multi-label mAP50-95 0.596 vs 0.595) at half the size and about 6x the CPU speed, but
picks the right single class less often (0.491 vs 0.575), mainly title vs section-heading.

Numbers come from the training run (`ml/training/train_layout.py`, Kaggle) and from
`ml/evaluation/layout_eval.py` (CPU; how to run: [ml/README.md](../../ml/README.md)). Raw
predictions and results are under `ml/outputs/phase-03/` (not committed).

## Setup

| Item | Value |
|---|---|
| Model | YOLO26s (9.96M parameters), from COCO weights, 11 classes, 1024 px input |
| Training data | DocLayNet-base pages + official DocLayNet boxes (6,910 pages) and IndicDLP Hindi + Gujarati (16,477 pages), labels mapped to our classes (see [models.md](../models.md)) |
| Training | Kaggle, one Tesla T4, batch 6, 39 epochs in 11 hours (time limit); no flips or rotation |
| Validation (tuning) | 400 random pages of the validation split, 200 per source |
| Test (reported) | Every test page: 499 DocLayNet + 2,064 IndicDLP (1,027 Hindi, 1,037 Gujarati) |
| Inference | ONNX Runtime 1.x on CPU, 4 threads, Intel i3-10100F |

Test pages were never used for training, threshold tuning or model selection.

## Training

Validation mAP50-95 (Ultralytics, all validation pages) per epoch:

| Epoch | 1 | 4 | 7 | 10 | 13 | 16 | 19 | 22 | 25 | **28** | 31 | 34 | 39 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mAP50-95 | 0.414 | 0.499 | 0.562 | 0.585 | 0.608 | 0.614 | 0.622 | 0.630 | 0.632 | **0.635** | 0.630 | 0.628 | 0.623 |

The best epoch (28) is the model kept. After it, training loss kept falling while
validation scores and validation loss drifted the wrong way: mild overfitting. More epochs
would not help; more data or a larger model would.

## Two ways to score a detector

mAP (mean average precision) ranks every predicted box by score and asks how many real
regions are found before how many false ones, at box overlaps (IoU) from 0.50 to 0.95.
How a prediction's **class** is counted changes the result a lot:

- **Single label** — each box gets its best-scoring class. This is what the backend returns.
- **Multi-label** — each box is counted once for every class scoring at least 0.001. This
  is how Ultralytics validation (and therefore most published YOLO numbers, including
  IndicDLP's) scores a model. A box the model thought was 60% section-heading and 30% title
  is credited as a title too.

Our evaluator reproduces Ultralytics' number in multi-label mode (0.607 vs 0.604 on the
same 295 IndicDLP test pages), so both columns below are computed the same way apart from
this one rule.

## Results (test split)

| Test pages | Multi-label mAP50-95 (Ultralytics protocol) | **Single-label mAP50-95 (what ships)** | Single-label mAP50 |
|---|---|---|---|
| All 2,563 | 0.628 | **0.533** | 0.700 |
| DocLayNet (mostly English) | 0.711 | **0.674** | 0.836 |
| IndicDLP Hindi + Gujarati | 0.596 | **0.491** | 0.657 |

The training run's own report (Ultralytics, GPU, PyTorch weights) gave 0.628 / 0.712 /
0.595: the ONNX file and the backend's decoding reproduce it, so nothing was lost in export.

Per class, mAP50-95:

| Class | DocLayNet single | DocLayNet multi | IndicDLP single | IndicDLP multi |
|---|---|---|---|---|
| title | 0.612 | 0.691 | **0.374** | 0.727 |
| section-heading | 0.602 | 0.669 | **0.304** | 0.527 |
| paragraph | 0.804 | 0.832 | 0.643 | 0.769 |
| list-item | 0.745 | 0.786 | 0.661 | 0.690 |
| table | 0.822 | 0.855 | 0.771 | 0.810 |
| figure | 0.666 | 0.677 | 0.593 | 0.699 |
| caption | 0.712 | 0.751 | **0.255** | 0.353 |
| header | 0.603 | 0.646 | 0.458 | 0.547 |
| footer | 0.595 | 0.624 | 0.509 | 0.546 |
| footnote | 0.654 | 0.687 | 0.534 | 0.572 |
| formula | 0.599 | 0.605 | **0.298** | 0.319 |

What the gap shows:

- **Title vs section-heading on Hindi/Gujarati pages.** Title loses half its score with a
  single label (0.73 to 0.37): the box is found, but the model's first choice is often
  section-heading. IndicDLP's newspapers and magazines have headline, sub-headline and
  section titles whose difference is size and position more than style, and our mapping
  folds them into two classes (title, section-heading). The confusion is real for users of
  the backend, which takes the first choice.
- **Captions and formulas on IndicDLP** are weak in both protocols (0.25-0.35). Captions
  look like short paragraphs; IndicDLP has few formulas (1,617 training boxes) and they are
  mostly inline in exam papers.
- **Lists** (one box per whole list in IndicDLP, one per item in DocLayNet) score close in
  both sources (0.66 and 0.75): the granularity mismatch did not break the class.

## Score threshold and overlap (validation)

The backend keeps a box when its best class scores at least a threshold, then removes
overlapping boxes of the same class (non-maximum suppression, NMS). F1 at IoU 0.5 of the
boxes kept, on 400 validation pages:

| Score >= | NMS IoU 0.3 | 0.4 | 0.5 | 0.6 | 0.7 |
|---|---|---|---|---|---|
| 0.15 | 0.826 | 0.823 | 0.821 | 0.816 | 0.809 |
| 0.20 | 0.832 | 0.830 | 0.828 | 0.826 | 0.821 |
| 0.25 | 0.833 | 0.832 | 0.831 | 0.829 | 0.826 |
| **0.30** | **0.837** | 0.836 | **0.836** | 0.835 | 0.832 |
| 0.40 | 0.836 | 0.836 | 0.836 | 0.836 | 0.835 |
| 0.50 | 0.829 | 0.829 | 0.829 | 0.828 | 0.828 |

The surface is flat; score 0.3 is best at every overlap. NMS IoU 0.3 and 0.5 tie within
0.001; 0.5 was chosen as the more usual setting, because a low overlap limit also removes
real neighbours of the same class that overlap a little (stacked list items, adjacent
paragraphs). On the test split these settings give:

| Test pages | Precision | Recall | F1 (IoU 0.5) |
|---|---|---|---|
| DocLayNet | 0.838 | 0.868 | 0.853 |
| IndicDLP Hindi + Gujarati | 0.822 | 0.721 | 0.768 |

On Hindi/Gujarati pages about one region in four is missed or given the wrong class.

## Speed

Median **1.17 s per page** (2,563 test pages; letterbox + model, 4 threads; NMS and
reading order add a few milliseconds). The model input is always 1024 x 1024, so the time
does not depend on the page size. This adds about one second to every page of a document;
faster options (INT8 quantisation, 800 px input) are measured in Phase 9.

## Comparison with IndicDLP's model

IndicDLP publishes three models trained on its full training set (42 classes, 12
languages): YOLOv10x (mAP50-95 57.7 on its test set), DocLayout-YOLO (54.5) and RoDLA
(53.1). Those numbers are not comparable with ours (11 classes, two languages), so their
model was run on the same 2,064 Hindi/Gujarati test pages, its 42 classes were mapped to
ours with the rules used for the ground truth (a list, header or footer box holding other
boxes scoring at least 0.2 is dropped; page numbers go to header or footer by position),
and both models were scored by the same evaluator.

The YOLOv10x file on Hugging Face is truncated (4.4 MB, a zip archive without its central
directory; its checksum matches the one the Hub lists, so the upload itself is broken) and
cannot be loaded. The comparison uses **DocLayout-YOLO** (`doclayout_yolo_indicdlp.pt`,
20.0M parameters, 1024 px input), the next best published model. RoDLA (4.1 GB,
InternImage-XL) is impractical on this machine.

| IndicDLP Hindi + Gujarati test (2,064 pages) | Ours (YOLO26s) | IndicDLP DocLayout-YOLO |
|---|---|---|
| Multi-label mAP50-95 (Ultralytics protocol) | **0.596** | 0.595 |
| Single-label mAP50-95 (one class per box) | 0.491 | **0.575** |
| Single-label mAP50 | 0.657 | **0.753** |
| Precision / recall / F1 at score 0.3, IoU 0.5 | 0.822 / 0.721 / 0.768 | 0.830 / 0.824 / **0.827** |
| Parameters | **9.96M** | 20.0M |
| CPU time per page (median, 4 threads) | **1.17 s** (ONNX Runtime) | 7.36 s (PyTorch) |
| Also trained on English (DocLayNet) | yes | no |

Per class, single label (multi-label in brackets):

| Class | Ours | DocLayout-YOLO |
|---|---|---|
| title | 0.374 (0.727) | **0.666** (0.717) |
| section-heading | 0.304 (0.527) | **0.498** (0.526) |
| paragraph | 0.643 (0.769) | **0.763** (0.774) |
| list-item | **0.661** (0.690) | 0.653 (0.662) |
| table | 0.771 (0.810) | **0.806** (0.813) |
| figure | 0.593 (0.699) | **0.693** (0.699) |
| caption | 0.255 (0.353) | **0.333** (0.353) |
| header | 0.458 (0.547) | **0.508** (0.530) |
| footer | 0.509 (0.546) | **0.519** (0.537) |
| footnote | **0.534** (0.572) | 0.525 (0.567) |
| formula | 0.298 (0.319) | **0.361** (0.366) |

What it shows:

- **Finding regions: equal.** Under the protocol published numbers use, the two models
  tie (0.596 vs 0.595), and per class within 0.03 except formula. Our model, half the size
  and also trained for English pages, finds Hindi/Gujarati regions as well as a model
  trained only on Indian documents.
- **Choosing one class: theirs is better (+0.08).** Their single-label score is close to
  their multi-label score (0.575 vs 0.595); ours drops by 0.105. The gap is almost all in
  title, section-heading and paragraph. Two likely reasons: their model was trained on the
  42 fine-grained IndicDLP labels (headline, sub-headline, section-title...), which teaches
  the size and position cues our two merged classes blur; and YOLOv10's one-to-one head is
  trained to give each object a single box with a single class, while our export uses the
  one-to-many head plus NMS, where a second-choice class can still win a box.
- **Speed: ours is about 6x faster** on this CPU, though the runtimes differ (ONNX Runtime
  vs PyTorch); half the parameters accounts for much of it.

Next steps for the class choice (not done in this phase): export YOLO26's end-to-end
(one-to-one) head and score it single-label, and train with the finer IndicDLP heading
labels before mapping them to ours.

## Limitations

- **Two training sources, mostly print.** Handwritten pages, forms, receipts and photos
  of documents are under-represented; form fields, signatures and stamps are not classes.
- **Images were shrunk to 1280 px and saved as JPEG** for training; production pages are
  rendered PDFs or uploads at their own resolution. The model input is 1024 px either way.
- **One corrupt training image** (of 23,387) was skipped; it was a file cut short when
  the upload folder build was interrupted. The builder now writes files atomically.
- **Lines and regions**: OCR lines are assigned to the region covering most of the line.
  A line crossing two columns, or a region the model missed, ends up in a catch-all `text`
  region, kept so no text is lost.

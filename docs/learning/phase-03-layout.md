# Phase 3 — Layout detection

Phase 3 trained our own layout detector: a model that draws boxes around the title,
paragraphs, lists, tables, figures, captions, headers, footers, footnotes and formulas on a
page. It was trained on two datasets mapped onto one class set, on a free cloud GPU, then
exported to ONNX and wired into the backend, which now groups OCR lines into those regions
and puts them in reading order. The measured results are in
[reports/phase-03-layout.md](../reports/phase-03-layout.md); this note explains the ideas
behind them.

For each topic: what we used, how it works, the versions, the alternatives we did not
choose, the benefits, common mistakes and interview questions.

---

## Versions used

| Area | Package / model | Version |
|---|---|---|
| Detector | Ultralytics YOLO26s (AGPL-3.0), from COCO weights | ultralytics 8.4.230 |
| Training | PyTorch on Kaggle (Tesla T4) | torch 2.11.0+cu130, Python 3.13 |
| Inference | ONNX Runtime (CPU), OpenCV NMS | 1.32, OpenCV 5.1 |
| Data | DocLayNet-base + official DocLayNet COCO boxes; IndicDLP (Hindi/Gujarati) | DocLayNet 1.0; IndicDLP HF revision in its manifest |
| Data tools | pyarrow, huggingface-hub, Pillow | 26.0, 2.6, 13.0 |

---

## 1. Object detection and the YOLO family

**What:** a detector outputs, for an image, a list of boxes, each with a class and a score.
Layout analysis is object detection where the "objects" are page regions.

**How it works (YOLO):**
- A CNN **backbone** turns the image into feature maps at three scales (strides 8, 16, 32:
  for a 1024 px input, grids of 128², 64² and 32² cells = 21,504 cells in total).
- A **neck** (feature pyramid) mixes coarse and fine features, so small footers and
  page-wide tables are both visible.
- A **head** predicts, at every cell, a box (distances to its four sides) and a score per
  class. Modern YOLOs are **anchor-free**: no predefined box shapes, every cell predicts
  directly. That is why our output is `[1, 15, 21504]`: 4 box numbers + 11 class scores for
  each of 21,504 cells.
- **Training** assigns each real box to the cells best placed to predict it (a "task-aligned"
  assigner), then minimises a box loss (IoU-based), an L1 loss on the box sides and a class
  loss (binary cross-entropy per class); those are the `box_loss`, `l1_loss` and `cls_loss`
  columns in the training log. Earlier YOLOs (v8, 11) also used a distribution focal loss;
  YOLO26 dropped it, which makes the export simpler.

**YOLO26 vs earlier:** YOLOv10 introduced a second "one-to-one" head trained so that each
object gets exactly one box, which removes the need for NMS at inference. YOLO26 keeps that
option. Our trained checkpoint and export use the standard one-to-many head
(`end2end: False` in the ONNX metadata), so the backend runs NMS itself. Always read the
exported model's metadata instead of assuming what the architecture "should" do.

**Alternatives:** two-stage detectors (Faster R-CNN, Mask R-CNN; accurate, slower on CPU);
DETR-style transformers (RT-DETR, D-FINE; no NMS, heavier); layout-specific models
(DocLayout-YOLO, PP-DocLayout; strong but with their own class sets); multimodal models
(LayoutLMv3; uses text too, non-commercial weights).

**Common mistakes**
- Assuming the export is end-to-end and skipping NMS: you get dozens of boxes per region.
- Forgetting that box coordinates are in the **letterboxed input**, not page pixels.

**Interview questions**
- What does "anchor-free" mean, and why did detectors move away from anchors?
- Why does a detector need feature maps at several scales?
- What problem does a one-to-one assignment head solve?

---

## 2. IoU, NMS, precision, recall and mAP

**What:** the vocabulary for judging detections.

**How it works:**
- **IoU** (intersection over union) of two boxes = overlap area / combined area. 1 means
  identical, 0 means disjoint. A prediction "matches" a real box if IoU ≥ a threshold.
- **NMS** (non-maximum suppression): sort a class's boxes by score, keep the best, drop
  others overlapping it by more than an IoU limit, repeat. "Class-wise" NMS does this per
  class, so a caption under a figure is not removed by the figure.
- **Precision** = correct predictions / all predictions. **Recall** = real boxes found /
  all real boxes. A higher score threshold raises precision and lowers recall.
- **AP** (average precision) for one class: rank all its predictions by score, walk down
  the list, and average the precision over recall levels 0, 0.01, …, 1 (COCO's 101-point
  interpolation). It summarises the whole precision–recall curve, not one threshold.
- **mAP50** = AP at IoU 0.5, averaged over classes. **mAP50-95** = average over IoU
  0.50, 0.55, …, 0.95: it also rewards tight boxes.

**What the measurements taught (see the report):**
- **The protocol changes the number.** Ultralytics validation lets a box count for every
  class scoring ≥ 0.001 ("multi-label"). The backend gives each box one class. On
  Hindi/Gujarati test pages that is 0.596 vs 0.491; for titles 0.73 vs 0.37. Both are
  "mAP50-95". Always state the protocol, and score what you actually ship.
- **Verify the evaluator** before trusting it: our COCO-style code reproduced Ultralytics'
  number within 0.004 once the multi-label rule was added, and has unit tests (a perfect
  prediction scores 1, a missed box halves AP, a box at IoU 0.8 counts only up to the 0.8
  threshold).
- mAP is computed with a very low threshold (0.001); the backend uses 0.3. The threshold
  was chosen on validation pages by F1, never on the test pages.

**Common mistakes**
- Comparing mAP across papers without checking class set, test set and protocol.
- Tuning the score threshold on the test set.
- Reporting mAP50 when localisation quality matters (it hides loose boxes).

**Interview questions**
- Why is mAP threshold-free, and why do you still need a threshold in production?
- What happens to mAP if NMS is too aggressive? Too lenient?
- Why can a model's mAP rise while its usefulness for a product does not?

---

## 3. Building one dataset from two: class mapping

**What:** DocLayNet (11 labels, mostly English) and IndicDLP (42 labels, 12 Indian
languages) mapped onto one 11-class set (`ml/data_prep/layout_classes.py`).

**How it works:**
- DocLayNet's labels define the set; each IndicDLP label maps to one of them or is dropped
  (table in [models.md](../models.md)).
- **Measure before mapping.** Containment statistics showed IndicDLP's `header`/`footer`
  are bands around page numbers (95–96%), and its lists are whole-list boxes. So container
  boxes holding other kept boxes are removed and their contents kept, page numbers become
  header/footer by position, and text inside a band becomes header/footer as in DocLayNet.
- **Check class counts after converting.** The first version turned footnotes inside footer
  bands into `footer`, leaving 74 of ~2,300 training footnotes. The counts exposed it.
- YOLO labels are `class cx cy w h`, normalised to 0–1, one line per box.

**Benefits:** one model for English and Indian pages; every mapping rule is written down,
tested and visible in the class counts.

**Common mistakes**
- Mapping by label name without looking at what the boxes cover (granularity mismatch).
- Mixing splits: train pages leaking into test makes scores meaningless.

**Interview questions**
- Two datasets annotate lists differently (per item vs per list). What can you do?
- How would you detect a mapping bug without looking at every page?

---

## 4. Getting data cheaply and training on a free GPU

**What:** download only what is needed, keep the upload small, and fit training into
Kaggle's limits (one T4, 12-hour sessions, 30 GPU hours a week).

**How it works:**
- **Partial downloads:** a zip keeps its table of contents at the end and parquet keeps
  statistics in its footer, so HTTP range requests can read just the index, then only the
  needed parts. IndicDLP's page names encode the language (`nv_gu_000112_0.png`), so only
  the page-name column was read (~1 KB per row group) to find Hindi/Gujarati rows. A bug
  first read the whole image column with it: always read only the leaf column you need.
- **Smaller upload:** training runs at 1024 px, so pages were shrunk to ≤ 1280 px JPEG:
  15.5 GB → 4.85 GB.
- **Local disk on Kaggle:** reading from the mounted input ran at 3–5 MB/s; copying to the
  notebook's disk first made image access ~500× faster.
- **Time limits:** Ultralytics checks its time budget only at the end of an epoch
  (~17 minutes here), then validates again; with 11 hours of training the run hit
  Kaggle's 12-hour kill during testing. Training now stops at 10 hours, and the script
  can test and export already-trained weights (`--weights`).
- **Augmentation for documents:** no flips or rotation (a mirrored page is not a page);
  mosaic (four pages tiled) teaches regions at varied positions and scales.

**Common mistakes**
- Writing output files in place: an interrupted job leaves a truncated file that a re-run
  skips as "done" (it happened once here; files are now written then renamed).
- Treating a time limit as exact when the check only happens between epochs.

**Interview questions**
- How would you train a detector that does not fit a 12-hour session?
- Which augmentations are wrong for documents, and why?

---

## 5. Transfer learning and overfitting

**What:** start from weights trained on COCO (everyday photos), replace the 80-class head
with an 11-class one, and train everything.

**How it works:** the backbone's early layers (edges, strokes, textures) transfer to any
image; later layers and the head adapt to page regions. 696 of 708 weight tensors were
reused; only the class-specific head layers started fresh.

**What the training curve showed:** validation mAP50-95 rose from 0.41 (epoch 1) to 0.635
(epoch 28) and then drifted down while training loss kept falling: mild **overfitting**.
The best epoch's weights are kept (`best.pt`). More epochs would not help; more varied data
or a larger model would.

**Interview questions**
- Why does a COCO-pretrained backbone help on documents, which look nothing like photos?
- How do you tell overfitting from a learning-rate problem on a training curve?

---

## 6. ONNX export and CPU inference

**What:** the trained PyTorch model exported to ONNX (a portable graph format) and run with
ONNX Runtime on the CPU; no PyTorch in the backend.

**How it works:**
- **Letterbox:** scale the page to fit 1024×1024 keeping its shape, centre it on grey (114)
  padding, RGB, 0–1, NCHW. This must match training exactly.
- **Decode:** for each of 21,504 candidates take the best class score; keep those ≥ 0.3;
  convert centre/size to corners; undo the padding and scale to get page pixels.
- **NMS:** OpenCV's `NMSBoxesBatched` (class-wise), IoU 0.5.
- **Check the export:** the same page through PyTorch and through ONNX + our decoding gave
  the same boxes within a pixel or two; on the full test set our CPU pipeline reproduced
  the training run's score (0.628 vs 0.628). Median 1.17 s per page on the i3.

**Alternatives:** OpenVINO (faster on Intel CPUs), INT8 quantisation (smaller and faster,
small accuracy cost), TensorRT (GPU only). These are measured in Phase 9.

**Common mistakes**
- Different resize or padding at inference than in training.
- Forgetting to clip boxes to the page, or to undo the padding offset.

**Interview questions**
- What is ONNX, and why use it instead of shipping PyTorch?
- How would you check that an exported model behaves exactly like the original?

---

## 7. Reading order and grouping lines into regions

**What:** turn detected boxes plus OCR lines into the page result: ordered regions, each
holding its lines.

**How it works:**
- **Line assignment:** a line belongs to the region covering most of its area (at least
  half); on a tie, the smaller region (a caption inside a figure). Lines outside every
  region go to a catch-all `text` region so no text is lost.
- **Recursive XY-cut:** find a horizontal gap that no region crosses and split the page
  there (read top part first); if none, find a vertical gap (read left part first); repeat
  inside each part. Two columns are read column by column; a full-width table below them
  comes after both.
- Headers come first and footnotes and footers last, wherever they sit.
- Figures, tables and formulas are kept even without text lines; empty text regions are
  dropped.

**Alternatives:** sort by top coordinate (breaks on columns); learned reading order
(LayoutReader; needs training data); graph-based ordering.

**Common mistakes**
- Sorting regions only by y: two-column pages interleave their columns.
- Dropping lines that no region covers.

**Interview questions**
- Where does XY-cut fail? (Hint: L-shaped layouts, overlapping boxes.)
- How would you order regions on a newspaper page with articles spanning columns?

---

## Phase 3 summary

- Our 10M-parameter detector finds layout regions on unseen pages with mAP50-95 0.674
  (DocLayNet) and 0.491 (Hindi/Gujarati) as the backend uses it, 0.711 / 0.596 under the
  protocol published numbers use; F1 0.85 / 0.77 at the chosen threshold.
- It runs in about 1.2 s per page on the development CPU through ONNX Runtime.
- The weakest spots are measured, not guessed: title vs section-heading on Indian
  newspapers and magazines, captions and formulas.
- Against IndicDLP's own DocLayout-YOLO on the same Hindi/Gujarati test pages, it finds
  regions equally well (0.596 vs 0.595, Ultralytics protocol) at half the size and about
  6x the speed, but picks the single class less well (0.491 vs 0.575). A baseline is only
  fair when it runs on the same pages, with the same class mapping and the same scorer.
- Always check a downloaded checkpoint: IndicDLP's YOLOv10x file is truncated on the Hub
  (its checksum matches, so the upload itself is broken), and a pickle checkpoint should be
  scanned for what it imports before it is loaded.

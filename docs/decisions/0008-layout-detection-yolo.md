# 0008 — Custom YOLO layout model initialised from IndicDLP

Status: Accepted

## Context
Layout detection must work on English, Hindi and Gujarati documents and include classes such
as form fields, handwriting, signatures and stamps. IndicDLP (MIT) provides 42 labels over 12
languages and published pretrained models (YOLOv10x reports mAP50-95 57.7 on its test set).

## Decision
Train a small YOLO model (nano/small, latest Ultralytics release) on Kaggle GPUs using
DocLayNet and a Hindi/Gujarati subset of IndicDLP, mapped to our own class set. Use the
IndicDLP YOLOv10x weights as initialisation/teacher and as the reference for comparison.
Export to ONNX for CPU inference.

## Alternatives
- **Use IndicDLP YOLOv10x directly:** good accuracy but ~30M parameters and missing some of
  our classes; kept as a baseline.
- **DocLayout-YOLO, PP-DocLayout:** strong pretrained models without our class set.
- **RT-DETR / D-FINE:** transformer detectors; slower on CPU.
- **LayoutLMv3, Detectron2:** non-commercial weights or heavy for CPU.

## Consequences
- A model we trained, with measured mAP against a published baseline.
- Ultralytics is AGPL-3.0: acceptable for this open repository; a closed commercial
  deployment would require a different detector or license.
- Signature/stamp examples may need manual annotation if IndicDLP lacks those classes.
- Phase 3 update: the first model's class set is the 11 DocLayNet classes (see
  [models.md](../models.md)); form fields, handwriting, signatures and stamps are not
  annotated in either dataset and are left out of this model.
- Phase 3 update: the model is YOLO26s (Ultralytics 8.4), started from its COCO
  weights rather than the IndicDLP YOLOv10x weights, whose 42-class head does not match our
  11 classes. YOLO26 can predict boxes end to end without non-maximum suppression (NMS),
  but the trained checkpoint and its ONNX export use the standard head (`end2end: False`),
  so the backend applies class-wise NMS itself (`vision/layout.py`); the decoding was
  verified to reproduce the training run's test score.
- Phase 3 update: the IndicDLP YOLOv10x file on Hugging Face is truncated and cannot be
  loaded, so the published reference is IndicDLP's DocLayout-YOLO, scored on the same
  2,064 Hindi/Gujarati test pages with its classes mapped to ours. Our model ties it under
  the Ultralytics protocol (mAP50-95 0.596 vs 0.595) at half the parameters and about 6x
  the CPU speed, but is behind with one class per box (0.491 vs 0.575), mostly title vs
  section-heading (docs/reports/phase-03-layout.md). The decision stands; the class choice
  is the target for the next layout model.

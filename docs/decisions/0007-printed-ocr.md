# 0007 — PP-OCRv5 via RapidOCR, with a Gujarati recognizer benchmark

Status: Accepted

## Context
Printed text must be recognized in Latin, Devanagari and Gujarati scripts on CPU. PP-OCRv5
provides English/Latin and Devanagari recognition models; Gujarati support in PaddleOCR is not
confirmed. PaddlePaddle installation on Windows is unreliable.

## Decision
- Text detection: PP-OCRv5 detection (DBNet) run through RapidOCR on ONNX Runtime.
- Recognition: PP-OCRv5 Latin and Devanagari models.
- Gujarati: benchmark Tesseract (`guj`), the IIIT Mozhi models and our own PP-OCR-style
  recognizer fine-tuned on Mozhi plus synthetic text; the best on the Mozhi-Gujarati test set
  ships.

## Alternatives
- **PaddleOCR runtime:** same models, harder installation on Windows.
- **Tesseract for all scripts:** weaker on degraded scans.
- **EasyOCR:** no Gujarati. **docTR:** Latin scripts only. **TrOCR-printed:** English only.
- **Surya:** multilingual, but license restrictions and heavy CPU use.
- **Vision-language OCR (Qwen-VL, olmOCR):** require a GPU.

## Consequences
- CPU-friendly, permissively licensed core.
- Gujarati printed OCR becomes a measured engineering task with a reproducible benchmark.
- Script identification must run before recognition to pick the right recognizer.

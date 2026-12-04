# 0009 — TrOCR for English handwriting, CRNN-CTC for Hindi and Gujarati

Status: Accepted

## Context
Handwriting must be recognized in three scripts on CPU. TrOCR's decoder and tokenizer are
English-only. Public Indic handwriting data (IIIT-INDIC-HW-WORDS, CC BY 4.0) is word-level.

## Decision
- Segmentation: a text detector fine-tuned on synthetic handwritten pages assembled from word
  images (IAM, IIIT) to split handwritten regions into words/lines.
- English: TrOCR-small (handwritten), fine-tuned on IAM; compared with TrOCR-base.
- Hindi and Gujarati: CRNN-CTC (CNN + BiLSTM + CTC) trained on IIIT word datasets.
- Evaluation with CER and WER on held-out test splits.

## Alternatives
- **TrOCR for all scripts:** requires replacing the decoder/tokenizer and much more data.
- **PARSeq / SVTR:** stronger scene-text recognizers; stretch goals.
- **Donut / VLMs:** heavy and English-centric.
- **Projection-profile segmentation:** fails on slanted or touching lines; used only as a
  baseline.

## Consequences
- Character-level CTC avoids tokenizer problems for Indic scripts and stays light on CPU.
- Indic handwriting accuracy is expected to be lower than English and is reported honestly.
- The TrOCR experiment doubles as the research-reproduction study (Phase 10).

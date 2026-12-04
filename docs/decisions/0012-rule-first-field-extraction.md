# 0012 — Rule-first field extraction; LLM output always validated

Status: Accepted

## Context
Extracted fields (totals, dates, tax IDs) drive business decisions. LLMs can produce plausible
but wrong values. No public Hindi/Gujarati invoice or form datasets exist for training
extraction models.

## Decision
Primary extraction uses rules, regular expressions and layout geometry (label–value pairing).
The local LLM may propose values for messy documents using a fixed JSON schema. Every value,
from any source, passes the same normalization and validation rules (formats, checksums where
applicable, arithmetic consistency, required fields); failures and low confidence produce
review flags.

## Alternatives
- **LLM-only extraction:** flexible but unverifiable.
- **LayoutLMv3:** non-commercial weights, English-only.
- **LiLT (MIT, language-independent layout transformer):** promising for multilingual
  extraction; a stretch goal fine-tuned on FUNSD/CORD.
- **Donut:** OCR-free but English-centric and heavy.

## Consequences
- Explainable, testable extraction with explicit validation errors.
- Rules require maintenance per document type.
- LLM assistance improves recall without being trusted blindly.

# 0006 — pypdfium2 for PDF rendering and text-layer extraction

Status: Accepted

## Context
PDFs must be rendered to images for vision models, and born-digital PDFs already contain exact
text with positions that should be used instead of OCR.

## Decision
Use pypdfium2 (Apache-2.0 / BSD-3-Clause, PDFium engine) for rendering and text extraction.
Pages with a usable text layer skip OCR.

## Alternatives
- **PyMuPDF:** fast and feature-rich, but AGPL-licensed.
- **pdf2image:** requires the external Poppler binaries.
- **pdfplumber / pdfminer.six:** good text extraction, no rendering.

## Consequences
- Permissive license, no external binaries.
- Born-digital pages are processed faster and with exact text.
- A heuristic decides whether a text layer is usable (some scanned PDFs contain garbage text
  layers); it is covered by tests.

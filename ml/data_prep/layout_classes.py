"""The layout class set and how each source dataset's labels map onto it.

The class ids are a contract with the exported model (and its model card): changing the
order means retraining. DocLayNet's 11 labels define the set because every one of them also
exists, sometimes split more finely, in IndicDLP. Classes from the Phase 0 proposal that
neither dataset annotates (form fields, handwriting, signatures, stamps) are left out of
this model; handwriting regions come from the Phase 5 segmentation model instead.
"""

CLASSES: tuple[str, ...] = (
    "title",
    "section-heading",
    "paragraph",
    "list-item",
    "table",
    "figure",
    "caption",
    "header",
    "footer",
    "footnote",
    "formula",
)
CLASS_ID: dict[str, int] = {name: index for index, name in enumerate(CLASSES)}

# DocLayNet labels (also used by DocLayNet-base). Page numbers are part of Page-header /
# Page-footer in DocLayNet, so the class set has no separate page-number class.
DOCLAYNET: dict[str, str] = {
    "Title": "title",
    "Section-header": "section-heading",
    "Text": "paragraph",
    "List-item": "list-item",
    "Table": "table",
    "Picture": "figure",
    "Caption": "caption",
    "Page-header": "header",
    "Page-footer": "footer",
    "Footnote": "footnote",
    "Formula": "formula",
}

# IndicDLP category ids 0-41 (data/indic.yaml in AI4Bharat/IndicDLP), in id order.
INDICDLP_NAMES: tuple[str, ...] = (
    "advertisement", "answer", "author", "chapter-title", "contact-info", "dateline",
    "figure", "figure-caption", "first-level-question", "flag", "folio", "footer",
    "footnote", "formula", "header", "headline", "index", "jumpline", "options",
    "ordered-list", "page-number", "paragraph", "placeholder-text", "quote", "reference",
    "second-level-question", "section-title", "sidebar", "sub-headline", "sub-ordered-list",
    "sub-section-title", "subsub-ordered-list", "subsub-section-title", "sub-unordered-list",
    "subsub-headline", "subsub-unordered-list", "table", "table-caption",
    "table-of-contents", "third-level-question", "unordered-list", "website-link",
)  # fmt: skip

# IndicDLP label -> class, or None to drop the box. Measured on the Hindi/Gujarati subset
# (see docs/datasets.md): header, footer, lists and questions are often containers around
# other boxes; data_prep.indicdlp_yolo drops a container when it holds kept boxes.
INDICDLP: dict[str, str | None] = {
    "chapter-title": "title",
    "headline": "title",
    "section-title": "section-heading",
    "sub-section-title": "section-heading",
    "subsub-section-title": "section-heading",
    "sub-headline": "section-heading",
    "subsub-headline": "section-heading",
    "paragraph": "paragraph",
    "answer": "paragraph",
    "author": "paragraph",
    "contact-info": "paragraph",
    "dateline": "paragraph",
    "jumpline": "paragraph",
    "quote": "paragraph",
    "reference": "paragraph",
    "website-link": "paragraph",
    "sidebar": "paragraph",
    # Exam questions and option rows are one box per item, like DocLayNet list items.
    # Lists are one box per whole list: a known granularity mismatch, measured per source.
    "first-level-question": "list-item",
    "second-level-question": "list-item",
    "third-level-question": "list-item",
    "options": "list-item",
    "ordered-list": "list-item",
    "sub-ordered-list": "list-item",
    "subsub-ordered-list": "list-item",
    "unordered-list": "list-item",
    "sub-unordered-list": "list-item",
    "subsub-unordered-list": "list-item",
    "table": "table",
    "figure": "figure",
    "advertisement": "figure",
    "figure-caption": "caption",
    "table-caption": "caption",
    "header": "header",
    "footer": "footer",
    "footnote": "footnote",
    "formula": "formula",
    # header or footer by vertical position (DocLayNet folds page numbers into these)
    "page-number": "header|footer",
    "folio": "header|footer",
    "flag": "header|footer",
    # Dropped: form blanks (inside paragraphs), and whole-page index / contents blocks.
    "placeholder-text": None,
    "index": None,
    "table-of-contents": None,
}
INDICDLP_POSITIONAL = "header|footer"
INDICDLP_CONTAINERS = frozenset(
    {"header", "footer", "sidebar", "advertisement"}
    | {name for name, target in INDICDLP.items() if target == "list-item"}
)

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

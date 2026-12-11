"""The page result stored in `pages.result` (versioned with PIPELINE_VERSION).

Boxes are [x0, y0, x1, y1] in pixels of the stored page image, origin top-left.
"""

from typing import Literal

from pydantic import BaseModel, Field

Box = tuple[int, int, int, int]
Script = Literal["latin", "devanagari", "gujarati", "unknown"]
TextSource = Literal["text_layer", "printed_ocr", "handwriting_ocr"]
RegionKind = Literal["printed", "handwritten", "digital"]


class Word(BaseModel):
    text: str
    bbox: Box
    confidence: float = Field(ge=0, le=1)


class Line(BaseModel):
    text: str
    bbox: Box
    confidence: float = Field(ge=0, le=1)
    source: TextSource
    script: Script
    words: list[Word] = Field(default_factory=list)


class Region(BaseModel):
    """A layout region: one of the layout model's classes (models/layout/card.yaml), or
    "text" for lines outside every detected region and for pages processed without layout."""

    id: str
    label: str
    bbox: Box
    confidence: float = Field(ge=0, le=1)
    script: Script
    kind: RegionKind
    reading_order: int
    lines: list[Line]


class Preprocessing(BaseModel):
    """Clean-up applied before OCR. Absent for pages read from the PDF text layer."""

    steps: list[str]
    # Clockwise rotation (0, 90, 180, 270) the page arrived with and was turned back from.
    rotation: int = 0
    # Degrees the page was rotated counter-clockwise to straighten it (0 if not deskewed).
    deskew_angle: float = 0.0


class PageResult(BaseModel):
    page_number: int
    width: int
    height: int
    dpi: int | None
    source: Literal["text_layer", "ocr", "empty"]
    regions: list[Region]
    preprocessing: Preprocessing | None = None
    tables: list[dict[str, object]] = Field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(line.text for region in self.regions for line in region.lines)


def union_box(boxes: list[Box]) -> Box:
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )

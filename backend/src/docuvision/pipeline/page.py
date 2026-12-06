"""Pipeline for one page: render, then digital text if present, otherwise preprocess + OCR.

Layout regions, script-specific recognisers and handwriting arrive in later phases; until
then each page has a single region holding all of its lines.
"""

import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageOps

from docuvision.ocr.engine import OcrEngine
from docuvision.pipeline.pdf import TextChar, render_page
from docuvision.pipeline.schemas import (
    Box,
    Line,
    PageResult,
    Preprocessing,
    Region,
    Script,
    Word,
    union_box,
)
from docuvision.pipeline.script import detect_script
from docuvision.vision.orientation import OrientationModel
from docuvision.vision.preprocess import PreprocessConfig, preprocess


@dataclass
class PageOutput:
    result: PageResult
    image: Image.Image
    has_text_layer: bool
    timings: dict[str, int] = field(default_factory=dict)

    @property
    def scripts(self) -> set[Script]:
        return {line.script for region in self.result.regions for line in region.lines} - {
            "unknown"
        }


class _Timer:
    def __init__(self) -> None:
        self.timings: dict[str, int] = {}

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self.timings[name] = round((time.perf_counter() - start) * 1000)


def process_pdf_page(
    path: Path,
    page_number: int,
    *,
    dpi: int,
    max_pixels: int,
    ocr: OcrEngine,
    preprocess_config: PreprocessConfig | None = None,
    orientation_model: OrientationModel | None = None,
) -> PageOutput:
    timer = _Timer()
    with timer.stage("render"):
        rendered = render_page(path, page_number, dpi=dpi, max_pixels=max_pixels)

    if rendered.has_text_layer:
        # Text-layer boxes come from PDF coordinates, so the rendered image stays as is.
        with timer.stage("text_layer"):
            lines = lines_from_text_layer(rendered.chars)
        result = build_page_result(
            page_number, rendered.image, rendered.dpi, lines, "text_layer", kind_digital=True
        )
        return PageOutput(result, rendered.image, True, timer.timings)

    return _ocr_page(
        page_number,
        rendered.image,
        rendered.dpi,
        ocr,
        preprocess_config,
        orientation_model,
        timer,
    )


def process_image(
    path: Path,
    *,
    max_pixels: int,
    ocr: OcrEngine,
    preprocess_config: PreprocessConfig | None = None,
    orientation_model: OrientationModel | None = None,
) -> PageOutput:
    timer = _Timer()
    with timer.stage("load"):
        image, dpi = load_image(path, max_pixels)
    return _ocr_page(1, image, dpi, ocr, preprocess_config, orientation_model, timer)


def _ocr_page(
    page_number: int,
    image: Image.Image,
    dpi: int | None,
    ocr: OcrEngine,
    config: PreprocessConfig | None,
    orientation_model: OrientationModel | None,
    timer: _Timer,
) -> PageOutput:
    """Preprocess (if configured), then OCR. The corrected image is the one stored, so the
    OCR boxes line up with what the user sees."""
    preprocessing: Preprocessing | None = None
    ocr_input = image
    if config is not None and config.steps:
        prepared = preprocess(image, config, dpi=dpi, orientation_model=orientation_model)
        image, ocr_input = prepared.image, prepared.ocr_image
        timer.timings.update(prepared.timings)
        preprocessing = Preprocessing(
            steps=list(prepared.applied),
            rotation=prepared.rotation,
            deskew_angle=prepared.deskew_angle,
        )
    with timer.stage("ocr"):
        lines = _ocr_lines(ocr_input, ocr)
    result = build_page_result(page_number, image, dpi, lines, "ocr", kind_digital=False)
    result.preprocessing = preprocessing
    return PageOutput(result, image, False, timer.timings)


def load_image(path: Path, max_pixels: int) -> tuple[Image.Image, int | None]:
    with Image.open(path) as source:
        dpi_info = source.info.get("dpi")
        # Phones record rotation in EXIF instead of rotating the pixels.
        image = ImageOps.exif_transpose(source).convert("RGB")
    if image.width * image.height > max_pixels:
        factor = (max_pixels / (image.width * image.height)) ** 0.5
        image = image.resize((int(image.width * factor), int(image.height * factor)))
    dpi = round(dpi_info[0]) if dpi_info and dpi_info[0] else None
    return image, dpi


def lines_from_text_layer(chars: list[TextChar]) -> list[Line]:
    """Group pdfium characters into words (split on spaces) and lines (split on breaks)."""
    lines: list[Line] = []
    words: list[Word] = []
    word_chars: list[TextChar] = []

    def end_word() -> None:
        boxes = [c.box for c in word_chars if c.box]
        if boxes:
            words.append(
                Word(
                    text="".join(c.char for c in word_chars), bbox=union_box(boxes), confidence=1.0
                )
            )
        word_chars.clear()

    def end_line() -> None:
        end_word()
        if words:
            text = " ".join(w.text for w in words)
            lines.append(
                Line(
                    text=text,
                    bbox=union_box([w.bbox for w in words]),
                    confidence=1.0,
                    source="text_layer",
                    script=detect_script(text),
                    words=list(words),
                )
            )
        words.clear()

    for char in chars:
        if char.char in "\r\n":
            end_line()
        elif char.char.isspace() or char.box is None:
            end_word()
        else:
            word_chars.append(char)
    end_line()
    return lines


def _ocr_lines(image: Image.Image, ocr: OcrEngine) -> list[Line]:
    return [
        Line(
            text=line.text,
            bbox=line.box,
            confidence=min(max(line.confidence, 0.0), 1.0),
            source="printed_ocr",
            script=detect_script(line.text),
        )
        for line in ocr.recognize(image)
    ]


def build_page_result(
    page_number: int,
    image: Image.Image,
    dpi: int | None,
    lines: list[Line],
    source: str,
    *,
    kind_digital: bool,
) -> PageResult:
    if not lines:
        return PageResult(
            page_number=page_number,
            width=image.width,
            height=image.height,
            dpi=dpi,
            source="empty",
            regions=[],
        )
    scripts = Counter(line.script for line in lines if line.script != "unknown")
    region_script: Script = scripts.most_common(1)[0][0] if scripts else "unknown"
    boxes: list[Box] = [line.bbox for line in lines]
    region = Region(
        id="r1",
        label="text",
        bbox=union_box(boxes),
        confidence=round(sum(line.confidence for line in lines) / len(lines), 4),
        script=region_script,
        kind="digital" if kind_digital else "printed",
        reading_order=1,
        lines=lines,
    )
    return PageResult(
        page_number=page_number,
        width=image.width,
        height=image.height,
        dpi=dpi,
        source="text_layer" if source == "text_layer" else "ocr",
        regions=[region],
    )

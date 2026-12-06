"""PDF access with pdfium: page count, rendering and the embedded text layer.

pdfium is not thread-safe, so every call goes through PDFIUM_LOCK. Each page opens the
document anew, which keeps calls short and safe to run from any worker thread.
"""

import math
import threading
from dataclasses import dataclass
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image

from docuvision.pipeline.schemas import Box

PDFIUM_LOCK = threading.Lock()

POINTS_PER_INCH = 72
# Fewer real characters than this means "no usable text layer" (e.g. a scanned page
# with only a page number), so the page goes to OCR instead.
MIN_TEXT_LAYER_CHARS = 10


@dataclass(frozen=True, slots=True)
class TextChar:
    char: str
    box: Box | None  # None for spaces and line breaks pdfium generates


@dataclass(frozen=True, slots=True)
class RenderedPage:
    image: Image.Image
    dpi: int
    chars: list[TextChar]

    @property
    def has_text_layer(self) -> bool:
        return sum(1 for c in self.chars if c.box and not c.char.isspace()) >= MIN_TEXT_LAYER_CHARS


def choose_dpi(width_pt: float, height_pt: float, dpi: int, max_pixels: int) -> int:
    """The requested DPI, lowered if the page would exceed the pixel budget."""
    pixels = (width_pt * dpi / POINTS_PER_INCH) * (height_pt * dpi / POINTS_PER_INCH)
    if pixels <= max_pixels:
        return dpi
    return max(36, math.floor(dpi * math.sqrt(max_pixels / pixels)))


def render_page(path: Path, page_number: int, *, dpi: int, max_pixels: int) -> RenderedPage:
    """Render one page (1-based) to RGB and read its text layer in image coordinates."""
    with PDFIUM_LOCK:
        pdf = pdfium.PdfDocument(path)
        try:
            page = pdf[page_number - 1]
            try:
                width_pt, height_pt = page.get_size()
                used_dpi = choose_dpi(width_pt, height_pt, dpi, max_pixels)
                bitmap = page.render(scale=used_dpi / POINTS_PER_INCH, may_draw_forms=True)
                image = bitmap.to_pil()
                # Character boxes are in unrotated PDF space; the converter maps them onto
                # the rendered bitmap, which already honours the page's /Rotate.
                chars = _read_chars(page, bitmap.get_posconv(page))
            finally:
                page.close()
        finally:
            pdf.close()
    return RenderedPage(image=image.convert("RGB"), dpi=used_dpi, chars=chars)


def _read_chars(page: pdfium.PdfPage, posconv: pdfium.PdfPosConv) -> list[TextChar]:
    textpage = page.get_textpage()
    try:
        chars: list[TextChar] = []
        for index in range(textpage.count_chars()):
            char = textpage.get_text_range(index, 1)
            if not char or char.isspace():
                chars.append(TextChar(char or " ", None))
                continue
            left, bottom, right, top = textpage.get_charbox(index)
            corners = [posconv.to_bitmap(x, y) for x in (left, right) for y in (bottom, top)]
            xs = [c[0] for c in corners]
            ys = [c[1] for c in corners]
            chars.append(TextChar(char, (min(xs), min(ys), max(xs), max(ys))))
        return chars
    finally:
        textpage.close()

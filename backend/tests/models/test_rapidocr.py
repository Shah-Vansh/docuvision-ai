"""Runs the real OCR models (slow: several seconds on CPU)."""

import pytest
from PIL import Image, ImageDraw, ImageFont

from docuvision.ocr.engine import RapidOcrEngine

pytestmark = pytest.mark.models


def test_rapidocr_reads_printed_english() -> None:
    image = Image.new("RGB", (900, 220), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=40)
    draw.text((30, 40), "Invoice No: INV-2026-0042", fill="black", font=font)
    draw.text((30, 130), "Total Amount: 12,450.00", fill="black", font=font)

    lines = RapidOcrEngine(threads=4).recognize(image)

    assert [line.text for line in lines] == ["Invoice No: INV-2026-0042", "Total Amount: 12,450.00"]
    assert all(line.confidence > 0.9 for line in lines)
    top, bottom = lines[0].box, lines[1].box
    assert top[3] <= bottom[1]  # first line is above the second

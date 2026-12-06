"""Test doubles shared by several test modules."""

from PIL import Image

from docuvision.ocr.engine import OcrLine


class FakeOcr:
    """Returns fixed lines instead of running a model; can be told to fail."""

    name = "fake"

    def __init__(self, lines: list[OcrLine] | None = None, fail_calls: set[int] | None = None):
        self.lines = (
            lines
            if lines is not None
            else [
                OcrLine("Invoice INV-42", (10, 10, 200, 40), 0.95),
                OcrLine("कुल राशि 500", (10, 60, 220, 90), 0.80),
            ]
        )
        self.fail_calls = fail_calls or set()
        self.calls = 0
        self.images: list[Image.Image] = []

    def recognize(self, image: Image.Image) -> list[OcrLine]:
        self.calls += 1
        self.images.append(image)
        if self.calls in self.fail_calls:
            raise RuntimeError("simulated OCR failure")
        return list(self.lines)

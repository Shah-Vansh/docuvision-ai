"""Small generated test files, so no binary fixtures live in the repository."""

import io

import numpy as np
import pypdfium2 as pdfium
from PIL import Image, ImageDraw


def pdf_bytes(pages: int = 1) -> bytes:
    pdf = pdfium.PdfDocument.new()
    try:
        for _ in range(pages):
            pdf.new_page(595, 842)  # A4 in points
        buffer = io.BytesIO()
        pdf.save(buffer)
        return buffer.getvalue()
    finally:
        pdf.close()


def image_bytes(fmt: str = "PNG", size: tuple[int, int] = (64, 48)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, "white").save(buffer, format=fmt)
    return buffer.getvalue()


def text_pdf_bytes(pages: list[list[str]], rotate: int = 0) -> bytes:
    """A PDF with a real text layer (Helvetica), one list of lines per page."""
    objects: list[bytes] = []
    page_ids = [5 + 2 * i for i in range(len(pages))]
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    kids = " ".join(f"{pid} 0 R" for pid in page_ids).encode()
    objects.append(b"<< /Type /Pages /Kids [" + kids + b"] /Count %d >>" % len(pages))
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    objects.append(b"<< >>")  # placeholder keeps numbering simple (object 4 unused)
    for i, lines in enumerate(pages):
        ops = [b"BT /F1 24 Tf 72 770 Td"]
        for n, line in enumerate(lines):
            escaped = line.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
            if n:
                ops.append(b"0 -40 Td")
            ops.append(b"(" + escaped.encode("latin-1") + b") Tj")
        ops.append(b"ET")
        stream = b"\n".join(ops)
        objects.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Rotate %d "
            b"/Resources << /Font << /F1 3 0 R >> >> /Contents %d 0 R >>"
            % (rotate, page_ids[i] + 1)
        )
        objects.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % off for off in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    return bytes(out)


def text_page(size: tuple[int, int] = (1000, 1300), ink: int = 0, paper: int = 255) -> Image.Image:
    """A page whose rows of word-like blocks stand in for text lines: no fonts needed, so
    preprocessing tests behave the same on every OS."""
    page = Image.new("L", size, paper)
    draw = ImageDraw.Draw(page)
    rng = np.random.default_rng(7)
    for top in range(120, size[1] - 150, 55):
        x = 90
        while x < size[0] - 160:
            width = int(rng.integers(40, 140))
            draw.rectangle((x, top, x + width, top + 22), fill=ink)
            x += width + int(rng.integers(18, 30))
    return page.convert("RGB")


def skewed(page: Image.Image, degrees: float) -> Image.Image:
    """Rotate counter-clockwise like a crooked scan, keeping the paper white."""
    return page.rotate(degrees, resample=Image.Resampling.BILINEAR, expand=True, fillcolor="white")

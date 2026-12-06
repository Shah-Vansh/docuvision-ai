"""Identify uploaded files by their content and check them against the limits.

The file name and the client's Content-Type are never trusted: a renamed executable
must not pass as a PDF. Only headers and metadata are read here; rendering pages
happens later in the worker.
"""

import warnings
from dataclasses import dataclass
from pathlib import Path

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_raw
from PIL import Image, UnidentifiedImageError

from docuvision.documents.exceptions import (
    EncryptedPdfError,
    ImageTooLargeError,
    InvalidDocumentError,
    TooManyPagesError,
    UnsupportedFileTypeError,
)
from docuvision.pipeline.pdf import PDFIUM_LOCK

# Enough bytes to recognise every supported signature.
SNIFF_BYTES = 16


@dataclass(frozen=True, slots=True)
class FileKind:
    name: str
    content_type: str
    extension: str


PDF = FileKind("pdf", "application/pdf", "pdf")
PNG = FileKind("png", "image/png", "png")
JPEG = FileKind("jpeg", "image/jpeg", "jpg")

_SIGNATURES: tuple[tuple[bytes, FileKind], ...] = (
    (b"%PDF-", PDF),
    (b"\x89PNG\r\n\x1a\n", PNG),
    (b"\xff\xd8\xff", JPEG),
)
_PIL_FORMATS = {PNG: "PNG", JPEG: "JPEG"}


def detect_kind(head: bytes) -> FileKind:
    """Return the file kind from its first bytes, or raise UnsupportedFileTypeError."""
    for signature, kind in _SIGNATURES:
        if head.startswith(signature):
            return kind
    raise UnsupportedFileTypeError()


def count_pages(path: Path, kind: FileKind, *, max_pages: int, max_image_pixels: int) -> int:
    """Validate the file and return its page count. Blocking: call from a thread."""
    if kind is PDF:
        return _count_pdf_pages(path, max_pages)
    _check_image(path, kind, max_image_pixels)
    return 1


def _count_pdf_pages(path: Path, max_pages: int) -> int:
    with PDFIUM_LOCK:
        try:
            pdf = pdfium.PdfDocument(path)
        except pdfium.PdfiumError as exc:
            if exc.err_code == pdfium_raw.FPDF_ERR_PASSWORD:
                raise EncryptedPdfError() from exc
            raise InvalidDocumentError() from exc
        try:
            pages = len(pdf)
        finally:
            pdf.close()

    if pages < 1:
        raise InvalidDocumentError("The PDF has no pages.")
    if pages > max_pages:
        raise TooManyPagesError(
            f"The document has {pages} pages; the maximum is {max_pages}.",
            details={"page_count": pages, "max_pages": max_pages},
        )
    return pages


def _check_image(path: Path, kind: FileKind, max_pixels: int) -> None:
    try:
        with warnings.catch_warnings():
            # Our own pixel limit applies; Pillow's warning would only add noise.
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(path) as image:  # reads the header only
                if image.format != _PIL_FORMATS[kind]:
                    raise InvalidDocumentError()
                width, height = image.size
                if width * height > max_pixels:
                    raise ImageTooLargeError(
                        details={"width": width, "height": height, "max_pixels": max_pixels}
                    )
                image.verify()  # structural check (e.g. PNG chunk checksums)
    except Image.DecompressionBombError as exc:
        raise ImageTooLargeError() from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise InvalidDocumentError() from exc

from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest

from docuvision.core.storage import LocalStorage, StorageError
from docuvision.documents.exceptions import (
    ImageTooLargeError,
    InvalidDocumentError,
    TooManyPagesError,
    UnsupportedFileTypeError,
)
from docuvision.documents.inspection import JPEG, PDF, PNG, count_pages, detect_kind
from docuvision.documents.service import (
    InvalidCursorError,
    decode_cursor,
    encode_cursor,
    sanitise_filename,
)
from tests.files import image_bytes, pdf_bytes


@pytest.mark.parametrize(
    ("head", "kind"),
    [(b"%PDF-1.7\n", PDF), (b"\x89PNG\r\n\x1a\n\x00", PNG), (b"\xff\xd8\xff\xe0", JPEG)],
)
def test_detects_supported_kinds_by_content(head: bytes, kind: object) -> None:
    assert detect_kind(head) is kind


@pytest.mark.parametrize("head", [b"MZ\x90\x00", b"PK\x03\x04", b"<html>", b"GIF89a"])
def test_rejects_other_content(head: bytes) -> None:
    with pytest.raises(UnsupportedFileTypeError):
        detect_kind(head)


def write(tmp_path: Path, data: bytes) -> Path:
    path = tmp_path / "file.bin"
    path.write_bytes(data)
    return path


def test_counts_pdf_pages(tmp_path: Path) -> None:
    path = write(tmp_path, pdf_bytes(3))
    assert count_pages(path, PDF, max_pages=50, max_image_pixels=10**7) == 3


def test_rejects_pdf_over_page_limit(tmp_path: Path) -> None:
    path = write(tmp_path, pdf_bytes(3))
    with pytest.raises(TooManyPagesError):
        count_pages(path, PDF, max_pages=2, max_image_pixels=10**7)


def test_rejects_corrupt_pdf(tmp_path: Path) -> None:
    path = write(tmp_path, b"%PDF-1.7\nthis is not a real pdf")
    with pytest.raises(InvalidDocumentError):
        count_pages(path, PDF, max_pages=50, max_image_pixels=10**7)


def test_image_counts_as_one_page(tmp_path: Path) -> None:
    path = write(tmp_path, image_bytes("JPEG"))
    assert count_pages(path, JPEG, max_pages=50, max_image_pixels=10**7) == 1


def test_rejects_image_over_pixel_limit(tmp_path: Path) -> None:
    path = write(tmp_path, image_bytes("PNG", (100, 100)))
    with pytest.raises(ImageTooLargeError):
        count_pages(path, PNG, max_pages=50, max_image_pixels=9_999)


def test_rejects_truncated_png(tmp_path: Path) -> None:
    path = write(tmp_path, image_bytes("PNG")[:40])
    with pytest.raises(InvalidDocumentError):
        count_pages(path, PNG, max_pages=50, max_image_pixels=10**7)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("invoice.pdf", "invoice.pdf"),
        ("../../etc/passwd.pdf", "passwd.pdf"),
        ("C:\\Users\\me\\scan.png", "scan.png"),
        ("bad\x00name\r\n.pdf", "badname.pdf"),
        ("बिल.pdf", "बिल.pdf"),
        ("", "document"),
        (None, "document"),
        ("..", "document"),
    ],
)
def test_sanitise_filename(raw: str | None, expected: str) -> None:
    assert sanitise_filename(raw) == expected


def test_sanitise_filename_limits_length() -> None:
    assert len(sanitise_filename("a" * 1000 + ".pdf")) == 255


def test_cursor_round_trip() -> None:
    created_at, document_id = datetime.now(UTC), uuid4()
    assert decode_cursor(encode_cursor(created_at, document_id)) == (created_at, document_id)


def test_garbage_cursor_is_rejected() -> None:
    with pytest.raises(InvalidCursorError):
        decode_cursor("not-a-cursor")


@pytest.mark.parametrize(
    "key", ["../secret.pdf", "originals/../../x.pdf", "/abs.pdf", "originals\\x.pdf", "noext"]
)
def test_storage_rejects_unsafe_keys(tmp_path: Path, key: str) -> None:
    with pytest.raises(StorageError):
        LocalStorage(tmp_path).path(key)


def test_storage_put_and_delete(tmp_path: Path) -> None:
    storage = LocalStorage(tmp_path)
    temp = storage.new_temp_path()
    temp.write_bytes(b"data")

    storage.put("originals/abc123.pdf", temp)

    assert storage.exists("originals/abc123.pdf")
    assert not temp.exists()
    storage.delete("originals/abc123.pdf")
    assert not storage.exists("originals/abc123.pdf")

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from docuvision.pipeline.page import process_image, process_pdf_page
from docuvision.pipeline.pdf import choose_dpi
from docuvision.pipeline.script import detect_script, languages_for
from docuvision.vision.preprocess import PreprocessConfig
from tests.fakes import FakeOcr
from tests.files import image_bytes, pdf_bytes, skewed, text_page, text_pdf_bytes


def write(tmp_path: Path, data: bytes, name: str = "doc.pdf") -> Path:
    path = tmp_path / name
    path.write_bytes(data)
    return path


def test_digital_pdf_uses_text_layer_without_ocr(tmp_path: Path) -> None:
    path = write(tmp_path, text_pdf_bytes([["Invoice No: INV-42", "Total: 1,350.00"]]))
    ocr = FakeOcr()

    output = process_pdf_page(path, 1, dpi=100, max_pixels=10**8, ocr=ocr)

    assert ocr.calls == 0
    assert output.has_text_layer
    result = output.result
    assert result.source == "text_layer"
    lines = result.regions[0].lines
    assert [line.text for line in lines] == ["Invoice No: INV-42", "Total: 1,350.00"]
    assert [w.text for w in lines[0].words] == ["Invoice", "No:", "INV-42"]
    assert lines[0].source == "text_layer"
    assert lines[0].script == "latin"
    # Boxes are inside the rendered image and the first line is above the second.
    x0, y0, x1, y1 = lines[0].bbox
    assert 0 <= x0 < x1 <= result.width
    assert 0 <= y0 < y1 <= result.height
    assert lines[0].bbox[3] <= lines[1].bbox[1]
    assert set(output.timings) == {"render", "text_layer"}


@pytest.mark.parametrize("rotate", [90, 180, 270])
def test_text_boxes_follow_page_rotation(tmp_path: Path, rotate: int) -> None:
    path = write(tmp_path, text_pdf_bytes([["Rotated page text"]], rotate=rotate))

    result = process_pdf_page(path, 1, dpi=72, max_pixels=10**8, ocr=FakeOcr()).result

    x0, y0, x1, y1 = result.regions[0].lines[0].bbox
    assert 0 <= x0 < x1 <= result.width
    assert 0 <= y0 < y1 <= result.height
    if rotate in (90, 270):
        assert result.width > result.height  # landscape after rotation


def test_scanned_pdf_page_goes_to_ocr(tmp_path: Path) -> None:
    path = write(tmp_path, pdf_bytes(1))
    ocr = FakeOcr()

    output = process_pdf_page(path, 1, dpi=72, max_pixels=10**8, ocr=ocr)

    assert ocr.calls == 1
    assert not output.has_text_layer
    assert output.result.source == "ocr"
    lines = output.result.regions[0].lines
    assert [line.script for line in lines] == ["latin", "devanagari"]
    assert all(line.source == "printed_ocr" for line in lines)
    assert output.scripts == {"latin", "devanagari"}


def test_page_without_any_text_is_empty(tmp_path: Path) -> None:
    path = write(tmp_path, pdf_bytes(1))

    result = process_pdf_page(path, 1, dpi=72, max_pixels=10**8, ocr=FakeOcr(lines=[])).result

    assert result.source == "empty"
    assert result.regions == []


def test_image_is_ocrd(tmp_path: Path) -> None:
    path = write(tmp_path, image_bytes("PNG", (300, 200)), "scan.png")

    output = process_image(path, max_pixels=10**8, ocr=FakeOcr())

    assert output.result.page_number == 1
    assert (output.result.width, output.result.height) == (300, 200)
    assert output.result.source == "ocr"


def test_oversized_image_is_scaled_down(tmp_path: Path) -> None:
    path = write(tmp_path, image_bytes("PNG", (400, 400)), "big.png")

    output = process_image(path, max_pixels=40_000, ocr=FakeOcr())

    assert output.image.width * output.image.height <= 40_000


def test_render_dpi_drops_to_fit_pixel_budget() -> None:
    assert choose_dpi(595, 842, 200, max_pixels=10**8) == 200
    lowered = choose_dpi(595, 842, 200, max_pixels=1_000_000)
    assert lowered < 200
    assert (595 * lowered / 72) * (842 * lowered / 72) <= 1_000_000


@pytest.mark.parametrize(
    ("text", "script"),
    [
        ("Invoice total", "latin"),
        ("कुल राशि", "devanagari"),
        ("કુલ રકમ", "gujarati"),
        ("12,450.00", "unknown"),
        ("GSTIN કુલ રકમ ૧૨", "gujarati"),
    ],
)
def test_detect_script(text: str, script: str) -> None:
    assert detect_script(text) == script


def test_languages_for_scripts() -> None:
    assert languages_for({"gujarati", "latin", "unknown"}) == ["en", "gu"]


def save_png(tmp_path: Path, image: Image.Image) -> Path:
    path = tmp_path / "scan.png"
    image.save(path)
    return path


def test_crooked_scan_is_straightened_before_ocr_and_stored_straight(tmp_path: Path) -> None:
    crooked = skewed(text_page(), 5.0)
    ocr = FakeOcr()

    output = process_image(
        save_png(tmp_path, crooked),
        max_pixels=10**8,
        ocr=ocr,
        preprocess_config=PreprocessConfig(steps=("deskew",)),
    )

    preprocessing = output.result.preprocessing
    assert preprocessing is not None
    assert preprocessing.steps == ["deskew"]
    assert preprocessing.deskew_angle == pytest.approx(-5.0, abs=0.3)
    # OCR saw the straightened page, and that page is what gets stored and measured.
    assert ocr.images[0].size == output.image.size
    assert (output.result.width, output.result.height) == output.image.size
    assert output.image.width > crooked.width
    assert {"load", "deskew", "ocr"} <= set(output.timings)


def test_binarized_image_feeds_ocr_but_colour_image_is_kept(tmp_path: Path) -> None:
    ocr = FakeOcr()

    output = process_image(
        save_png(tmp_path, text_page(ink=60)),
        max_pixels=10**8,
        ocr=ocr,
        preprocess_config=PreprocessConfig(steps=("binarize",)),
    )

    assert set(np.unique(np.asarray(ocr.images[0]))) <= {0, 255}
    assert 60 in np.unique(np.asarray(output.image))
    assert output.result.preprocessing is not None
    assert output.result.preprocessing.steps == ["binarize"]


def test_without_preprocessing_the_page_has_no_preprocessing_record(tmp_path: Path) -> None:
    output = process_image(save_png(tmp_path, text_page()), max_pixels=10**8, ocr=FakeOcr())

    assert output.result.preprocessing is None


def test_text_layer_pages_are_never_preprocessed(tmp_path: Path) -> None:
    path = write(tmp_path, text_pdf_bytes([["Invoice No: INV-42", "Total: 1,350.00"]]))

    output = process_pdf_page(
        path,
        1,
        dpi=100,
        max_pixels=10**8,
        ocr=FakeOcr(),
        preprocess_config=PreprocessConfig(steps=("deskew", "binarize")),
    )

    assert output.result.preprocessing is None
    assert "deskew" not in output.timings

"""Perspective correction on a synthetic phone photo: a page warped onto a dark desk."""

import cv2
import numpy as np
from PIL import Image, ImageDraw

from docuvision.vision.perspective import find_page_quad, order_corners, warp_page
from docuvision.vision.preprocess import PreprocessConfig, estimate_skew, preprocess, to_gray
from tests.files import text_page

CORNERS = np.array([[260, 140], [1180, 220], [1120, 1460], [180, 1380]], dtype=np.float32)


def photo_of(page: Image.Image, desk: int = 70) -> Image.Image:
    """The page, as if photographed at an angle on a desk."""
    source = np.asarray(page)
    height, width = source.shape[:2]
    flat = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], np.float32)
    matrix = cv2.getPerspectiveTransform(flat, CORNERS)
    canvas = cv2.warpPerspective(
        source,
        matrix,
        (1400, 1600),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(desk, desk, desk),
    )
    return Image.fromarray(canvas)


def test_finds_the_sheet_corners_in_a_photo() -> None:
    quad = find_page_quad(to_gray(np.asarray(photo_of(text_page()))))

    assert quad is not None
    assert np.abs(quad - CORNERS).max() < 12  # within a few pixels at full size


def test_warped_page_is_flat_and_keeps_the_page_shape() -> None:
    page = text_page()
    photo = np.asarray(photo_of(page))
    quad = find_page_quad(to_gray(photo))
    assert quad is not None

    flat = warp_page(photo, quad)

    height, width = flat.shape[:2]
    assert abs(width / height - page.width / page.height) < 0.05
    angle = estimate_skew(to_gray(flat), 15)
    assert angle is not None and abs(angle) < 0.5


def test_flat_scans_are_left_alone() -> None:
    assert find_page_quad(to_gray(np.asarray(text_page()))) is None


def test_a_table_border_on_a_white_page_is_not_mistaken_for_the_page() -> None:
    page = text_page()
    ImageDraw.Draw(page).rectangle((60, 80, 940, 1200), outline=(0, 0, 0), width=6)

    assert find_page_quad(to_gray(np.asarray(page))) is None


def test_order_corners() -> None:
    shuffled = CORNERS[[2, 0, 3, 1]]

    assert np.array_equal(order_corners(shuffled), CORNERS)


def test_preprocess_records_the_perspective_step() -> None:
    result = preprocess(photo_of(text_page()), PreprocessConfig(steps=("perspective",)))

    assert result.applied == ["perspective"]
    assert "perspective" in result.timings

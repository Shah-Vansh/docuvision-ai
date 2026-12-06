"""Preprocessing on synthetic pages (see tests.files.text_page)."""

import numpy as np
import pytest
from PIL import Image

from docuvision.vision.preprocess import (
    ALL_STEPS,
    PreprocessConfig,
    binarize,
    denoise,
    enhance_contrast,
    estimate_skew,
    preprocess,
    to_gray,
)
from tests.files import skewed, text_page


def gray(image: Image.Image) -> np.ndarray:
    return to_gray(np.asarray(image.convert("RGB")))


@pytest.mark.parametrize("degrees", [4.0, -7.0, 1.5, 12.0])
def test_estimates_the_angle_that_straightens_the_page(degrees: float) -> None:
    angle = estimate_skew(gray(skewed(text_page(), degrees)), max_degrees=15)

    assert angle is not None
    assert angle == pytest.approx(-degrees, abs=0.3)


def test_straight_page_is_left_alone() -> None:
    page = text_page()

    result = preprocess(page, PreprocessConfig(steps=("deskew",)))

    assert result.applied == []
    assert result.deskew_angle == 0.0
    assert result.image.size == page.size
    assert "deskew" in result.timings


def test_blank_page_has_no_skew() -> None:
    assert estimate_skew(gray(Image.new("RGB", (800, 1000), "white")), 15) is None


def test_deskew_straightens_and_keeps_the_whole_page() -> None:
    crooked = skewed(text_page(), 5.0)

    result = preprocess(crooked, PreprocessConfig(steps=("deskew",)))

    assert result.applied == ["deskew"]
    assert result.deskew_angle == pytest.approx(-5.0, abs=0.3)
    assert result.image.width > crooked.width  # canvas grows, corners are not cut off
    assert result.ocr_image is result.image  # no photometric step requested
    residual = estimate_skew(gray(result.image), 15)
    assert residual is not None and abs(residual) < 0.3


def test_photometric_steps_feed_ocr_only_and_run_in_fixed_order() -> None:
    page = text_page()

    result = preprocess(page, PreprocessConfig(steps=("binarize", "contrast", "denoise")))

    assert result.applied == ["denoise", "contrast", "binarize"]
    assert result.image.size == page.size
    assert np.array_equal(np.asarray(result.image), np.asarray(page))
    assert set(np.unique(np.asarray(result.ocr_image))) <= {0, 255}
    assert list(ALL_STEPS) == [
        "perspective",
        "orient",
        "deskew",
        "denoise",
        "contrast",
        "binarize",
    ]


def shadowed_page() -> np.ndarray:
    """Dark grey text on paper that darkens from left (white) to right (deep shadow)."""
    page = gray(text_page(ink=60)).astype(np.float64)
    light = np.linspace(1.0, 0.35, page.shape[1])[None, :]
    return (page * light).astype(np.uint8)


def test_local_thresholds_survive_shadows_where_otsu_fails() -> None:
    page = shadowed_page()
    paper = gray(text_page()) == 255  # where the page has no text

    white_paper = {
        method: float(np.mean(binarize(page, method)[paper] == 255))
        for method in ("otsu", "adaptive", "sauvola")
    }

    assert white_paper["otsu"] < 0.8  # the shadowed side turns black
    assert white_paper["sauvola"] > 0.97
    assert white_paper["adaptive"] > 0.97


def test_binarized_text_stays_black() -> None:
    page = shadowed_page()
    text = gray(text_page()) == 0

    assert np.mean(binarize(page, "sauvola")[text] == 0) > 0.9


def test_contrast_lifts_faded_text() -> None:
    text = gray(text_page()) == 0
    rng = np.random.default_rng(2)
    faded = gray(text_page(ink=200, paper=230)).astype(np.float64)
    faded = np.clip(faded + rng.normal(0, 3, faded.shape), 0, 255).astype(np.uint8)

    lifted = enhance_contrast(faded)

    def separation(page: np.ndarray) -> float:
        return float(page[~text].mean() - page[text].mean())

    assert separation(lifted) > separation(faded) * 1.4


def test_denoise_smooths_noisy_paper() -> None:
    rng = np.random.default_rng(1)
    noisy = np.clip(230 + rng.normal(0, 8, (300, 300)), 0, 255).astype(np.uint8)

    assert denoise(noisy).std() < noisy.std() / 4

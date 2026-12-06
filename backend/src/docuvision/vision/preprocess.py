"""Configurable image clean-up before OCR (OpenCV).

Two kinds of step:

- **Geometric** steps (perspective, orient, deskew) change where things are. Their output
  becomes the stored page image, so OCR boxes line up with what the user sees.
- **Photometric** steps (denoise, contrast, binarize) only change pixel values. They feed
  OCR but are never shown, because a binarized page is unpleasant to read.

Steps always run in the order of ALL_STEPS, whatever order the configuration lists them.
Which steps help is measured, not assumed: neural OCR models are trained on natural images
and binarization can make them worse.
"""

import time
from dataclasses import dataclass, field
from typing import get_args

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from docuvision.core.config import BinarizeMethod, PreprocessStep
from docuvision.vision.orientation import OrientationModel, Rotation, detect_orientation, turn_back
from docuvision.vision.perspective import find_page_quad, warp_page

# Execution order, whatever order the configuration lists the steps in.
ALL_STEPS: tuple[PreprocessStep, ...] = get_args(PreprocessStep)
GEOMETRIC_STEPS: frozenset[PreprocessStep] = frozenset({"perspective", "orient", "deskew"})

Gray = NDArray[np.uint8]

# Skew is estimated on a downscaled copy: faster, and the angle does not depend on size.
SKEW_ANALYSIS_MAX_SIDE = 1200
# Pages with less ink than this (blank) or more (photos, dark scans) are not deskewed.
MIN_INK_RATIO = 0.002
MAX_INK_RATIO = 0.4
DEFAULT_DPI = 200
WHITE = (255, 255, 255)


@dataclass(frozen=True, slots=True)
class PreprocessConfig:
    steps: tuple[PreprocessStep, ...] = ("deskew",)
    binarize_method: BinarizeMethod = "sauvola"
    # Scans are rarely skewed more than this; larger angles are orientation problems.
    max_skew_degrees: float = 15.0
    # Smaller corrections are skipped: resampling blurs text more than the skew hurts.
    min_skew_degrees: float = 0.3


@dataclass(slots=True)
class PreprocessResult:
    image: Image.Image  # RGB after geometric steps: stored and used for coordinates
    ocr_image: Image.Image  # same geometry, after photometric steps: fed to OCR
    applied: list[PreprocessStep] = field(default_factory=list)
    rotation: Rotation = 0  # clockwise rotation found by `orient` and turned back
    deskew_angle: float = 0.0  # degrees rotated counter-clockwise to straighten the page
    timings: dict[str, int] = field(default_factory=dict)


def preprocess(
    image: Image.Image,
    config: PreprocessConfig,
    *,
    dpi: int | None = None,
    orientation_model: OrientationModel | None = None,
) -> PreprocessResult:
    rgb = np.asarray(image.convert("RGB"))
    result_applied: list[PreprocessStep] = []
    timings: dict[str, int] = {}
    rotation: Rotation = 0
    deskew_angle = 0.0
    wanted = set(config.steps)
    if "orient" in wanted and orientation_model is None:
        raise ValueError("the 'orient' step needs an orientation model")

    if "perspective" in wanted:
        start = time.perf_counter()
        quad = find_page_quad(to_gray(rgb))
        if quad is not None:
            rgb = warp_page(rgb, quad)
            result_applied.append("perspective")
        timings["perspective"] = _ms(start)

    if "orient" in wanted and orientation_model is not None:
        start = time.perf_counter()
        decision = detect_orientation(Image.fromarray(rgb), orientation_model)
        if decision.rotation:
            rgb = np.asarray(turn_back(Image.fromarray(rgb), decision.rotation))
            rotation = decision.rotation
            result_applied.append("orient")
        timings["orient"] = _ms(start)

    if "deskew" in wanted:
        start = time.perf_counter()
        angle = estimate_skew(to_gray(rgb), config.max_skew_degrees)
        if angle is not None and abs(angle) >= config.min_skew_degrees:
            rgb = rotate(rgb, angle)
            deskew_angle = round(angle, 2)
            result_applied.append("deskew")
        timings["deskew"] = _ms(start)

    corrected = Image.fromarray(rgb)
    photometric = [s for s in ALL_STEPS if s in wanted and s not in GEOMETRIC_STEPS]
    if not photometric:
        return PreprocessResult(
            corrected, corrected, result_applied, rotation, deskew_angle, timings
        )

    gray = to_gray(rgb)
    for step in photometric:
        start = time.perf_counter()
        if step == "denoise":
            gray = denoise(gray)
        elif step == "contrast":
            gray = enhance_contrast(gray)
        elif step == "binarize":
            gray = binarize(gray, config.binarize_method, dpi=dpi or DEFAULT_DPI)
        result_applied.append(step)
        timings[step] = _ms(start)
    ocr_image = Image.fromarray(gray).convert("RGB")
    return PreprocessResult(corrected, ocr_image, result_applied, rotation, deskew_angle, timings)


# ---------------------------------------------------------------- geometric


def estimate_skew(gray: Gray, max_degrees: float) -> float | None:
    """Angle (degrees, counter-clockwise) that makes text lines horizontal, or None.

    Projection-profile method: text lines produce sharp peaks and valleys in the row sums
    of a binarized page only when they are horizontal. Try angles, keep the sharpest
    profile (coarse 1 degree search, then 0.1 degree refinement). Works for any script;
    the Devanagari and Gujarati headline (shirorekha) makes peaks even sharper.
    """
    small = _downscale(gray, SKEW_ANALYSIS_MAX_SIDE)
    ink = _u8(cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1])
    ratio = cv2.countNonZero(ink) / ink.size
    if not MIN_INK_RATIO <= ratio <= MAX_INK_RATIO:
        return None

    def sharpness(angle: float) -> float:
        rotated = rotate(ink, angle, fill=0, interpolation=cv2.INTER_NEAREST)
        profile = rotated.sum(axis=1, dtype=np.float64)
        return float(np.sum(np.diff(profile) ** 2))

    coarse = np.arange(-max_degrees, max_degrees + 0.5, 1.0)
    best = max(coarse, key=sharpness)
    fine = np.arange(best - 1.0, best + 1.05, 0.1)
    best = max(fine, key=sharpness)
    return float(best)


def rotate(
    pixels: NDArray[np.uint8],
    angle: float,
    *,
    fill: int | tuple[int, int, int] | None = None,
    interpolation: int = cv2.INTER_LINEAR,
) -> NDArray[np.uint8]:
    """Rotate counter-clockwise by `angle` degrees, enlarging the canvas so nothing is cut."""
    height, width = pixels.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_width = round(height * sin + width * cos)
    new_height = round(height * cos + width * sin)
    matrix[0, 2] += new_width / 2 - width / 2
    matrix[1, 2] += new_height / 2 - height / 2
    if fill is None:
        fill = WHITE if pixels.ndim == 3 else 255
    return _u8(
        cv2.warpAffine(
            pixels,
            matrix,
            (new_width, new_height),
            flags=interpolation,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=fill,
        )
    )


# ---------------------------------------------------------------- photometric


def to_gray(rgb: NDArray[np.uint8]) -> Gray:
    return _u8(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))


def denoise(gray: Gray) -> Gray:
    """Non-local means: removes scanner and sensor noise while keeping stroke edges.

    OpenCV's default windows (7, 21) cost ~10 s on a 200 DPI A4 page on a 4-core CPU;
    (5, 9) costs ~1.7 s and still removes most noise. The most expensive step: measure it.
    """
    return _u8(cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=5, searchWindowSize=9))


def enhance_contrast(gray: Gray) -> Gray:
    """CLAHE: local histogram equalization that lifts faded text without blowing out paper."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return _u8(clahe.apply(gray))


def binarize(gray: Gray, method: BinarizeMethod, *, dpi: int = DEFAULT_DPI) -> Gray:
    """Black text on white. Otsu: one global threshold. Adaptive and Sauvola: local
    thresholds that survive shadows and uneven lighting."""
    window = _odd(round(dpi * 0.15))  # ~2.5 mm: a few character heights
    if method == "otsu":
        return _u8(cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1])
    if method == "adaptive":
        return _u8(
            cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, window, 15
            )
        )
    return sauvola(gray, window)


def sauvola(gray: Gray, window: int, k: float = 0.2, dynamic_range: float = 128.0) -> Gray:
    """Sauvola threshold T = mean * (1 + k * (std / R - 1)), computed with box filters."""
    values = gray.astype(np.float64)
    mean = cv2.boxFilter(values, -1, (window, window), borderType=cv2.BORDER_REFLECT)
    mean_sq = cv2.boxFilter(values * values, -1, (window, window), borderType=cv2.BORDER_REFLECT)
    std = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))
    threshold = mean * (1.0 + k * (std / dynamic_range - 1.0))
    return np.where(values > threshold, 255, 0).astype(np.uint8)


# ---------------------------------------------------------------- helpers


def _downscale(gray: Gray, max_side: int) -> Gray:
    height, width = gray.shape
    scale = max_side / max(height, width)
    if scale >= 1:
        return gray
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return _u8(cv2.resize(gray, size, interpolation=cv2.INTER_AREA))


def _u8(pixels: object) -> NDArray[np.uint8]:
    """OpenCV's type stubs return a generic matrix; these functions always give uint8."""
    return np.asarray(pixels, dtype=np.uint8)


def _odd(value: int) -> int:
    value = max(value, 3)
    return value if value % 2 else value + 1


def _ms(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)

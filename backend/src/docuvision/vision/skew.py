"""Skew: the small angle that makes text lines horizontal. Used by the deskew step and by
the orientation headline check, which needs level lines to see a headline."""

import cv2
import numpy as np
from numpy.typing import NDArray

Gray = NDArray[np.uint8]

# Skew is estimated on a downscaled copy: faster, and the angle does not depend on size.
SKEW_ANALYSIS_MAX_SIDE = 1200
# Pages with less ink than this (blank) or more (photos, dark scans) are not deskewed.
MIN_INK_RATIO = 0.002
MAX_INK_RATIO = 0.4
WHITE = (255, 255, 255)


def estimate_skew(gray: Gray, max_degrees: float) -> float | None:
    """Angle (degrees, counter-clockwise) that makes text lines horizontal, or None.

    Projection-profile method: text lines produce sharp peaks and valleys in the row sums
    of a binarized page only when they are horizontal. Try angles, keep the sharpest
    profile (coarse 1 degree search, then 0.1 degree refinement). Works for any script;
    the Devanagari and Gujarati headline (shirorekha) makes peaks even sharper.
    """
    small = downscale(gray, SKEW_ANALYSIS_MAX_SIDE)
    ink = u8(cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1])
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
    return u8(
        cv2.warpAffine(
            pixels,
            matrix,
            (new_width, new_height),
            flags=interpolation,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=fill,
        )
    )


def downscale(gray: Gray, max_side: int) -> Gray:
    height, width = gray.shape
    scale = max_side / max(height, width)
    if scale >= 1:
        return gray
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return u8(cv2.resize(gray, size, interpolation=cv2.INTER_AREA))


def u8(pixels: object) -> NDArray[np.uint8]:
    """OpenCV's type stubs return a generic matrix; these functions always give uint8."""
    return np.asarray(pixels, dtype=np.uint8)

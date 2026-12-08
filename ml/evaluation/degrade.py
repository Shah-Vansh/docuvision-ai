"""Synthetic damage applied to clean pages, so each preprocessing step can be tested
against the problem it is meant to fix. Every function is deterministic given its `rng`.

| Name | Simulates | Fixed by |
|---|---|---|
| clean | nothing (checks a step does no harm) | - |
| skew | crooked scan, 3-8 degrees | deskew |
| rotated | page fed sideways or upside down | orient |
| noise | sensor / scanner noise and a little blur | denoise |
| low_contrast | faded print under uneven light | contrast, binarize |
| photo | phone photo at an angle on a desk | perspective |
"""

from collections.abc import Callable

import cv2
import numpy as np
from numpy.random import Generator
from PIL import Image

Degradation = Callable[[Image.Image, Generator], Image.Image]


def clean(image: Image.Image, rng: Generator) -> Image.Image:
    return image


def skew(image: Image.Image, rng: Generator) -> Image.Image:
    angle = float(rng.uniform(3, 8)) * (1 if rng.random() < 0.5 else -1)
    return image.rotate(angle, resample=Image.Resampling.BILINEAR, expand=True, fillcolor="white")


def rotated(image: Image.Image, rng: Generator) -> Image.Image:
    """Clockwise quarter turn of 90, 180 or 270 degrees."""
    clockwise = int(rng.choice([90, 180, 270]))
    return image.rotate(-clockwise, expand=True)


def noise(image: Image.Image, rng: Generator) -> Image.Image:
    pixels = np.asarray(image.convert("RGB")).astype(np.float64)
    pixels = cv2.GaussianBlur(pixels, (3, 3), 0.8)
    pixels += rng.normal(0, 18, pixels.shape[:2])[:, :, None]
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


def low_contrast(image: Image.Image, rng: Generator) -> Image.Image:
    pixels = np.asarray(image.convert("RGB")).astype(np.float64)
    faded = pixels * 0.45 + 140  # ink becomes grey, paper stays light
    width = pixels.shape[1]
    start = float(rng.uniform(0.95, 1.0))
    end = float(rng.uniform(0.5, 0.65))
    light = np.linspace(start, end, width)
    if rng.random() < 0.5:
        light = light[::-1]
    return Image.fromarray(np.clip(faded * light[None, :, None], 0, 255).astype(np.uint8))


def photo(image: Image.Image, rng: Generator) -> Image.Image:
    """The page on a darker desk, seen at an angle (each corner pulled in randomly)."""
    source = np.asarray(image.convert("RGB"))
    height, width = source.shape[:2]
    margin = int(0.12 * max(height, width))
    canvas_w, canvas_h = width + 2 * margin, height + 2 * margin
    jitter = 0.07 * min(height, width)
    corners = np.array(
        [
            [margin, margin],
            [margin + width, margin],
            [margin + width, margin + height],
            [margin, margin + height],
        ],
        dtype=np.float32,
    ) + rng.uniform(-jitter, jitter, (4, 2)).astype(np.float32)
    flat = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(flat, corners)
    desk = int(rng.integers(40, 95))
    warped = cv2.warpPerspective(
        source,
        matrix,
        (canvas_w, canvas_h),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(desk, desk, desk),
    )
    return Image.fromarray(warped)


DEGRADATIONS: dict[str, Degradation] = {
    "clean": clean,
    "skew": skew,
    "rotated": rotated,
    "noise": noise,
    "low_contrast": low_contrast,
    "photo": photo,
}

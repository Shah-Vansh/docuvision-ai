"""Whole-page orientation: is the page upright, sideways (90/270) or upside down (180)?

Two signals, because neither is enough alone:

1. **PP-LCNet document orientation model** (ONNX, 4 classes). Reliable for sideways pages in
   every script we tried, and for upright vs upside down on Latin and Gujarati.
2. **Headline (shirorekha) check.** Devanagari draws a continuous line along the top of every
   word. The model (trained mostly on Chinese and Latin) mistakes it for a Latin baseline and
   calls upright Hindi "upside down". When lines show a strong headline, its position (top or
   bottom of the line) decides 0 vs 180 instead of the model.

Thresholds are provisional and are measured in the Phase 2 benchmark.
"""

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
from numpy.typing import NDArray
from PIL import Image

Rotation = Literal[0, 90, 180, 270]
ROTATIONS: tuple[Rotation, ...] = (0, 90, 180, 270)

# The model sees the whole page shrunk to 224 px; it was trained that way, and larger inputs
# (tiles at higher resolution) made it worse on Hindi and Gujarati in our tests.
RESIZE_SHORT = 256
CROP = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

SIDEWAYS_MIN_CONFIDENCE = 0.6
FLIP_MIN_CONFIDENCE = 0.8
# Headline: the densest row of a text line covers this share of the line's inked columns.
# Devanagari measured ~0.96, Latin at most ~0.72.
HEADLINE_MIN_DENSITY = 0.8
# ...and stands out from the rest of the line (letters hang below a headline).
HEADLINE_MIN_PEAK_RATIO = 1.8
HEADLINE_MIN_LINES = 3
HEADLINE_MIN_AGREEMENT = 0.75
INK_THRESHOLD = 128


class OrientationModel(Protocol):
    def predict(self, image: Image.Image) -> tuple[Rotation, float]:
        """Clockwise rotation the page content shows, and the model's confidence."""
        ...


@dataclass(frozen=True, slots=True)
class OrientationDecision:
    rotation: Rotation  # clockwise rotation found; the page is turned back by this much
    confidence: float
    method: Literal["model", "headline", "none"]


class OnnxOrientationClassifier:
    """PP-LCNet doc orientation on ONNX Runtime. Loads on first use, safe across threads."""

    def __init__(self, model_path: Path, threads: int) -> None:
        self._path = model_path
        self._threads = threads
        self._session: Any = None
        self._lock = threading.Lock()

    def _load(self) -> Any:
        with self._lock:
            if self._session is None:
                import onnxruntime as ort  # heavy import, deferred on purpose

                options = ort.SessionOptions()
                options.intra_op_num_threads = self._threads
                options.inter_op_num_threads = 1
                options.log_severity_level = 3  # the exported graph has harmless warnings
                self._session = ort.InferenceSession(
                    str(self._path), options, providers=["CPUExecutionProvider"]
                )
            return self._session

    def predict(self, image: Image.Image) -> tuple[Rotation, float]:
        session = self._load()
        logits = session.run(None, {session.get_inputs()[0].name: model_input(image)})[0][0]
        probabilities = _softmax_if_needed(np.asarray(logits, dtype=np.float64))
        index = int(probabilities.argmax())
        return ROTATIONS[index], float(probabilities[index])


def model_input(image: Image.Image) -> NDArray[np.float32]:
    """Resize short side to 256, centre-crop 224, ImageNet-normalise, NCHW float32."""
    rgb = image.convert("RGB")
    scale = RESIZE_SHORT / min(rgb.size)
    rgb = rgb.resize(
        (max(CROP, round(rgb.width * scale)), max(CROP, round(rgb.height * scale))),
        Image.Resampling.BILINEAR,
    )
    left, top = (rgb.width - CROP) // 2, (rgb.height - CROP) // 2
    pixels = np.asarray(rgb.crop((left, top, left + CROP, top + CROP)), dtype=np.float32) / 255.0
    return ((pixels - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)


def _softmax_if_needed(values: NDArray[np.float64]) -> NDArray[np.float64]:
    if np.all(values >= 0) and abs(values.sum() - 1.0) < 1e-3:
        return values  # the exported model already ends with softmax
    exp = np.exp(values - values.max())
    return np.asarray(exp / exp.sum(), dtype=np.float64)


def detect_orientation(image: Image.Image, model: OrientationModel) -> OrientationDecision:
    label, confidence = model.predict(image)
    rotation: int = 0
    if label in (90, 270) and confidence >= SIDEWAYS_MIN_CONFIDENCE:
        rotation = label
        image = turn_back(image, label)

    headline = headline_position(np.asarray(image.convert("L")))
    if headline is not None:
        position, confidence = headline
        flip = position == "bottom"
        method: Literal["model", "headline", "none"] = "headline"
    else:
        if rotation:  # ask again about the now-horizontal page
            label, confidence = model.predict(image)
        flip = label == 180 and confidence >= FLIP_MIN_CONFIDENCE
        method = "model"
    if flip:
        rotation = (rotation + 180) % 360
    if rotation == 0 and method == "model":
        method = "none"
    return OrientationDecision(_as_rotation(rotation), round(confidence, 3), method)


def turn_back(image: Image.Image, rotation: int) -> Image.Image:
    """Undo a clockwise rotation (lossless: whole quarter turns only)."""
    if rotation == 0:
        return image
    transpose = {
        90: Image.Transpose.ROTATE_90,  # PIL's ROTATE_90 turns counter-clockwise
        180: Image.Transpose.ROTATE_180,
        270: Image.Transpose.ROTATE_270,
    }[rotation]
    return image.transpose(transpose)


def headline_position(
    gray: NDArray[np.uint8],
) -> tuple[Literal["top", "bottom"], float] | None:
    """Where the headline sits in text lines and the share of lines that agree, or None
    if lines have no strong headline."""
    ink = gray < INK_THRESHOLD
    rows = ink.sum(axis=1).astype(np.float64)
    if rows.max(initial=0) == 0:
        return None
    on = rows > max(1.0, rows.max() * 0.05)
    top = bottom = 0
    for start, end in _runs(on):
        if end - start < 8:  # specks, underlines, table rules
            continue
        band = rows[start:end]
        inked_columns = int(ink[start:end].any(axis=0).sum())
        peak = int(band.argmax())
        if band[peak] / max(inked_columns, 1) < HEADLINE_MIN_DENSITY:
            continue
        if band[peak] < HEADLINE_MIN_PEAK_RATIO * band.mean():
            continue  # evenly dense band (a bar, a filled box): no headline
        position = peak / (end - start)
        if position < 0.4:
            top += 1
        elif position > 0.6:
            bottom += 1
    total = top + bottom
    if total < HEADLINE_MIN_LINES:
        return None
    if top / total >= HEADLINE_MIN_AGREEMENT:
        return "top", top / total
    if bottom / total >= HEADLINE_MIN_AGREEMENT:
        return "bottom", bottom / total
    return None


def _runs(mask: NDArray[np.bool_]) -> list[tuple[int, int]]:
    """[start, end) index pairs of consecutive True values."""
    padded = np.concatenate(([False], mask, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def _as_rotation(value: int) -> Rotation:
    if value == 90:
        return 90
    if value == 180:
        return 180
    if value == 270:
        return 270
    return 0

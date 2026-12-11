"""Page layout: find regions (title, paragraph, table, ...), then give them a reading order.

The detector is our YOLO26s model (models/layout/card.yaml), trained on DocLayNet and the
Hindi/Gujarati part of IndicDLP; training and test results are in docs/reports. It sees the
page letterboxed to 1024x1024 and returns, for each of 21,504 candidate boxes, its centre,
size and a score per class. Overlapping candidates for the same region are removed with
non-maximum suppression (NMS); the export keeps this step outside the model.

Reading order uses recursive XY-cut: split the page at the widest empty horizontal or
vertical gap between regions, read the parts top-to-bottom or left-to-right, and repeat.
Page headers come first and footnotes and footers last, whatever their position.
"""

import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

INPUT_SIZE = 1024
PAD_VALUE = 114  # grey letterbox padding, as in training
# Chosen on 400 validation pages, never on test pages (docs/reports/phase-03-layout.md):
# F1 at IoU 0.5 was 0.81-0.84 across scores 0.15-0.5 and NMS IoU 0.3-0.7; score 0.3 was best
# at every NMS setting, and NMS IoU 0.3-0.5 tied within 0.001.
MIN_SCORE = 0.3
NMS_IOU = 0.5
MAX_REGIONS = 300

LABELS: tuple[str, ...] = (
    "title",
    "section-heading",
    "paragraph",
    "list-item",
    "table",
    "figure",
    "caption",
    "header",
    "footer",
    "footnote",
    "formula",
)
FIRST = frozenset({"header"})
LAST = ("footnote", "footer")

Box = tuple[int, int, int, int]  # x0, y0, x1, y1 in page pixels


@dataclass(frozen=True, slots=True)
class LayoutRegion:
    label: str
    bbox: Box
    score: float


class LayoutModel(Protocol):
    def detect(self, image: Image.Image) -> list[LayoutRegion]:
        """Regions found on the page, in no particular order."""
        ...


@dataclass(frozen=True, slots=True)
class Letterbox:
    scale: float
    pad_x: int
    pad_y: int


def letterbox(image: Image.Image, size: int = INPUT_SIZE) -> tuple[NDArray[np.float32], Letterbox]:
    """Fit the page into size x size keeping its shape; grey bars fill the rest."""
    rgb = image.convert("RGB")
    scale = min(size / rgb.width, size / rgb.height)
    width, height = max(1, round(rgb.width * scale)), max(1, round(rgb.height * scale))
    pad_x, pad_y = (size - width) // 2, (size - height) // 2
    canvas = np.full((size, size, 3), PAD_VALUE, dtype=np.uint8)
    resized = np.asarray(rgb.resize((width, height), Image.Resampling.BILINEAR))
    canvas[pad_y : pad_y + height, pad_x : pad_x + width] = resized
    tensor = (canvas.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
    return np.ascontiguousarray(tensor), Letterbox(scale, pad_x, pad_y)


def decode(
    output: NDArray[np.float32],
    box: Letterbox,
    page_size: tuple[int, int],
    *,
    min_score: float = MIN_SCORE,
    nms_iou: float = NMS_IOU,
) -> list[LayoutRegion]:
    """Model output [4 + classes, candidates] -> regions in page pixels, after NMS."""
    scores = output[4:]
    classes = scores.argmax(axis=0)
    best = scores[classes, np.arange(scores.shape[1])]
    keep = best >= min_score
    if not keep.any():
        return []
    cx, cy, w, h = output[:4, keep]
    classes, best = classes[keep], best[keep]
    # Page coordinates: undo padding and scaling, clip to the page.
    page_w, page_h = page_size
    x0 = np.clip((cx - w / 2 - box.pad_x) / box.scale, 0, page_w)
    y0 = np.clip((cy - h / 2 - box.pad_y) / box.scale, 0, page_h)
    x1 = np.clip((cx + w / 2 - box.pad_x) / box.scale, 0, page_w)
    y1 = np.clip((cy + h / 2 - box.pad_y) / box.scale, 0, page_h)
    rects = np.stack([x0, y0, x1 - x0, y1 - y0], axis=1)
    chosen = cv2.dnn.NMSBoxesBatched(
        rects.tolist(), best.tolist(), classes.tolist(), min_score, nms_iou, top_k=MAX_REGIONS
    )
    regions = []
    for index in np.asarray(chosen, dtype=np.int64).reshape(-1):
        bbox = (round(x0[index]), round(y0[index]), round(x1[index]), round(y1[index]))
        if bbox[2] > bbox[0] and bbox[3] > bbox[1]:
            regions.append(LayoutRegion(LABELS[classes[index]], bbox, float(best[index])))
    return regions


class OnnxLayoutDetector:
    """The layout model on ONNX Runtime. Loads on first use, safe across threads."""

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
                options.log_severity_level = 3
                self._session = ort.InferenceSession(
                    str(self._path), options, providers=["CPUExecutionProvider"]
                )
            return self._session

    def detect(self, image: Image.Image) -> list[LayoutRegion]:
        session = self._load()
        tensor, box = letterbox(image)
        output = session.run(None, {session.get_inputs()[0].name: tensor})[0][0]
        return decode(np.asarray(output, dtype=np.float32), box, image.size)


# ---------------------------------------------------------------- reading order


def reading_order(regions: Sequence[LayoutRegion]) -> list[int]:
    """Indices of regions in reading order: headers, body by XY-cut, then footnotes, footers."""
    boxes = [region.bbox for region in regions]
    first = [i for i, region in enumerate(regions) if region.label in FIRST]
    last = [[i for i, region in enumerate(regions) if region.label == label] for label in LAST]
    body = [i for i, region in enumerate(regions) if region.label not in FIRST | set(LAST)]
    ordered = _xy_cut(first, boxes) + _xy_cut(body, boxes)
    for group in last:
        ordered += _xy_cut(group, boxes)
    return ordered


def _xy_cut(indices: list[int], boxes: Sequence[Box]) -> list[int]:
    if len(indices) <= 1:
        return list(indices)
    for axis in (1, 0):  # rows first (top to bottom), then columns (left to right)
        groups = _split(indices, boxes, axis)
        if len(groups) > 1:
            return [i for group in groups for i in _xy_cut(group, boxes)]
    return sorted(indices, key=lambda i: (boxes[i][1], boxes[i][0]))


def _split(indices: list[int], boxes: Sequence[Box], axis: int) -> list[list[int]]:
    """Groups separated by an empty gap along the axis (0 = x, 1 = y), in order."""
    ordered = sorted(indices, key=lambda i: boxes[i][axis])
    groups: list[list[int]] = [[ordered[0]]]
    end = boxes[ordered[0]][axis + 2]
    for i in ordered[1:]:
        if boxes[i][axis] >= end:
            groups.append([i])
        else:
            groups[-1].append(i)
        end = max(end, boxes[i][axis + 2])
    return groups


# ---------------------------------------------------------------- lines -> regions


def overlap(inner: Box, outer: Box) -> float:
    """Share of inner's area that lies inside outer."""
    width = min(inner[2], outer[2]) - max(inner[0], outer[0])
    height = min(inner[3], outer[3]) - max(inner[1], outer[1])
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    if width <= 0 or height <= 0 or area <= 0:
        return 0.0
    return width * height / area


def assign(
    line_boxes: Sequence[Box], region_boxes: Sequence[Box], min_overlap: float = 0.5
) -> list[int | None]:
    """Region index for each line: the one covering most of it (smaller region on a tie),
    or None when no region covers at least min_overlap of the line."""
    result: list[int | None] = []
    for line in line_boxes:
        best: int | None = None
        best_key: tuple[float, int] | None = None
        for index, region in enumerate(region_boxes):
            share = overlap(line, region)
            if share < min_overlap:
                continue
            key = (share, -(region[2] - region[0]) * (region[3] - region[1]))
            if best_key is None or key > best_key:
                best, best_key = index, key
        result.append(best)
    return result

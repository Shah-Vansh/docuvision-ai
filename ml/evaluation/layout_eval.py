"""Evaluate the shipped layout model: the ONNX file plus the backend's own decoding and NMS.

The training report (Ultralytics, on a GPU) scores best.pt with Ultralytics' own NMS. This
scores exactly what the backend runs, on the CPU of the development machine, and chooses
the backend's score threshold and NMS overlap on the validation split.

    uv run python -m evaluation.layout_eval predict --split val --pages 400
    uv run python -m evaluation.layout_eval predict --split test
    uv run python -m evaluation.layout_eval tune      # validation: threshold and NMS IoU
    uv run python -m evaluation.layout_eval score     # test: mAP per source and class

`predict` keeps every candidate box scoring >= 0.001 (before NMS) for each page in
outputs/phase-03/predictions/<split>/<source>/<page>.npz, and skips pages already done,
so an interrupted run resumes. `tune` and `score` then run in seconds.

mAP follows COCO: average precision per class over IoU 0.50:0.05:0.95 with 101-point
interpolation, averaged over classes that have test boxes. Two protocols are reported:

- single label: one class per box, the best-scoring one, exactly as the backend returns.
- multi-label: every class scoring >= 0.001 for a box counts as its own detection, with
  NMS IoU 0.7. This is how Ultralytics validation scores a model (and so how published
  YOLO numbers, including IndicDLP's, are computed); it reproduces Ultralytics' figure
  within 0.004 on 295 IndicDLP test pages (0.607 vs 0.604). It credits a box whose right
  class was only the second choice, so it is higher.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from data_prep.doclaynet_yolo import data_root
from data_prep.layout_classes import CLASSES

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "phase-03"
MODEL = ROOT.parent / "models" / "layout" / "model.onnx"
SOURCES = ("doclaynet", "indicdlp")
IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)
KEEP_SCORE = 0.001  # candidates stored for scoring; mAP needs the low-score tail
MAX_DETECTIONS = 300
ULTRALYTICS_NMS_IOU = 0.7


def dataset_root() -> Path:
    return data_root() / "kaggle" / "docuvision-layout"


# ------------------------------------------------------------------ ground truth


def read_labels(
    path: Path, width: int, height: int
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """YOLO label file -> (boxes [n, 4] x0 y0 x1 y1 in pixels, classes [n])."""
    rows = [line.split() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        return np.zeros((0, 4)), np.zeros(0, dtype=np.int64)
    data = np.array(rows, dtype=np.float64)
    cx, cy, w, h = data[:, 1] * width, data[:, 2] * height, data[:, 3] * width, data[:, 4] * height
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    return boxes, data[:, 0].astype(np.int64)


# ------------------------------------------------------------------ metrics


def iou_matrix(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
    """IoU between every box in a [n, 4] and every box in b [m, 4]."""
    x0 = np.maximum(a[:, None, 0], b[None, :, 0])
    y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2])
    y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def match(
    pred: NDArray[np.float64], scores: NDArray[np.float64], truth: NDArray[np.float64]
) -> NDArray[np.bool_]:
    """True positives [n_pred, n_thresholds]: greedy by score, each truth box used once."""
    hits = np.zeros((len(pred), len(IOU_THRESHOLDS)), dtype=bool)
    if len(pred) == 0 or len(truth) == 0:
        return hits
    ious = iou_matrix(pred, truth)
    order = np.argsort(-scores, kind="stable")
    for t, threshold in enumerate(IOU_THRESHOLDS):
        used = np.zeros(len(truth), dtype=bool)
        for i in order:
            candidates = np.where(~used & (ious[i] >= threshold), ious[i], -1.0)
            j = int(candidates.argmax())
            if candidates[j] >= threshold:
                used[j] = True
                hits[i, t] = True
    return hits


def average_precision(
    hits: NDArray[np.bool_], scores: NDArray[np.float64], total: int
) -> NDArray[np.float64]:
    """AP per IoU threshold (COCO 101-point interpolation)."""
    if total == 0:
        return np.full(len(IOU_THRESHOLDS), np.nan)
    if len(scores) == 0:
        return np.zeros(len(IOU_THRESHOLDS))
    order = np.argsort(-scores, kind="stable")
    hits = hits[order]
    tp = np.cumsum(hits, axis=0)
    fp = np.cumsum(~hits, axis=0)
    recall = tp / total
    precision = tp / np.maximum(tp + fp, 1)
    points = np.linspace(0, 1, 101)
    result = []
    for t in range(len(IOU_THRESHOLDS)):
        envelope = np.maximum.accumulate(precision[::-1, t])[::-1]  # best precision to the right
        index = np.searchsorted(recall[:, t], points, side="left")
        result.append(np.mean([envelope[i] if i < len(envelope) else 0.0 for i in index]))
    return np.array(result)


@dataclass
class ClassTally:
    """Everything needed for one class's AP over many pages."""

    scores: list[NDArray[np.float64]]
    hits: list[NDArray[np.bool_]]
    total: int = 0

    def add(self, scores: NDArray[np.float64], hits: NDArray[np.bool_], total: int) -> None:
        self.scores.append(scores)
        self.hits.append(hits)
        self.total += total

    def ap(self) -> NDArray[np.float64]:
        scores = np.concatenate(self.scores) if self.scores else np.zeros(0)
        hits = np.concatenate(self.hits) if self.hits else np.zeros((0, len(IOU_THRESHOLDS)), bool)
        return average_precision(hits, scores, self.total)


# ------------------------------------------------------------------ predictions


@dataclass
class Page:
    source: str
    stem: str
    image: Path
    label: Path


def pages(split: str, limit: int | None, seed: int = 0) -> list[Page]:
    root = dataset_root()
    found = []
    for source in SOURCES:
        images = sorted((root / source / "images" / split).glob("*.jpg"))
        if limit:
            images = sorted(
                random.Random(seed).sample(images, min(limit // len(SOURCES), len(images)))
            )
        found += [
            Page(source, path.stem, path, root / source / "labels" / split / f"{path.stem}.txt")
            for path in images
        ]
    return found


def predict(split: str, limit: int | None, threads: int) -> None:
    from docuvision.vision.layout import OnnxLayoutDetector, letterbox
    from PIL import Image

    detector = OnnxLayoutDetector(MODEL, threads=threads)
    session = detector._load()
    name = session.get_inputs()[0].name
    todo = pages(split, limit)
    times = []
    for count, page in enumerate(todo, 1):
        target = OUTPUT / "predictions" / split / page.source / f"{page.stem}.npz"
        if target.is_file():
            continue
        with Image.open(page.image) as image:
            started = time.perf_counter()
            tensor, box = letterbox(image)
            output = session.run(None, {name: tensor})[0][0]
            times.append(time.perf_counter() - started)
            size = image.size
        scores = output[4:]
        keep = scores.max(axis=0) >= KEEP_SCORE
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            target,
            raw=output[:, keep].astype(np.float32),
            letterbox=np.array([box.scale, box.pad_x, box.pad_y]),
            size=np.array(size),
        )
        if count % 50 == 0:
            print(f"{count}/{len(todo)} pages, median {statistics.median(times):.2f} s", flush=True)
    if times:
        timing = {"split": split, "pages": len(times), "median_s": statistics.median(times)}
        (OUTPUT / f"timing-{split}.json").write_text(json.dumps(timing), encoding="utf-8")
        print(timing)


Detections = tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.float64], tuple[int, int]]


def detections(
    path: Path, min_score: float, nms_iou: float, multi_label: bool = False
) -> Detections:
    """(boxes x0 y0 x1 y1, classes, scores, page size) for one stored page."""
    from docuvision.vision.layout import Letterbox, decode

    data = np.load(path)
    scale, pad_x, pad_y = data["letterbox"]
    size = (int(data["size"][0]), int(data["size"][1]))
    if multi_label:
        return _multi_label(
            data["raw"], (float(scale), float(pad_x), float(pad_y)), size, min_score, nms_iou
        )
    regions = decode(
        data["raw"],
        Letterbox(float(scale), int(pad_x), int(pad_y)),
        size,
        min_score=min_score,
        nms_iou=nms_iou,
    )
    regions = sorted(regions, key=lambda r: -r.score)[:MAX_DETECTIONS]
    boxes = np.array([r.bbox for r in regions], dtype=np.float64).reshape(-1, 4)
    classes = np.array([CLASSES.index(r.label) for r in regions], dtype=np.int64)
    scores = np.array([r.score for r in regions], dtype=np.float64)
    return boxes, classes, scores, size


def _multi_label(
    raw: NDArray[np.float32],
    letterbox: tuple[float, float, float],
    size: tuple[int, int],
    min_score: float,
    nms_iou: float,
) -> Detections:
    import cv2

    scale, pad_x, pad_y = letterbox
    width, height = size
    cx, cy, w, h = raw[:4]
    x0 = np.clip((cx - w / 2 - pad_x) / scale, 0, width)
    y0 = np.clip((cy - h / 2 - pad_y) / scale, 0, height)
    x1 = np.clip((cx + w / 2 - pad_x) / scale, 0, width)
    y1 = np.clip((cy + h / 2 - pad_y) / scale, 0, height)
    class_scores = raw[4:].T  # [candidates, classes]
    candidate, classes = np.nonzero(class_scores > min_score)
    scores = class_scores[candidate, classes]
    boxes = np.stack([x0, y0, x1, y1], axis=1)[candidate].astype(np.float64)
    rects = np.column_stack([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]])
    kept = cv2.dnn.NMSBoxesBatched(
        rects.tolist(), scores.tolist(), classes.tolist(), min_score, nms_iou
    )
    kept = np.asarray(kept, dtype=np.int64).reshape(-1)
    kept = kept[np.argsort(-scores[kept], kind="stable")][:MAX_DETECTIONS]
    return boxes[kept], classes[kept].astype(np.int64), scores[kept].astype(np.float64), size


def evaluate(
    split: str,
    sources: Sequence[str],
    min_score: float,
    nms_iou: float,
    multi_label: bool = False,
) -> dict[str, object]:
    """mAP per class, plus precision/recall/F1 at IoU 0.5 for the kept boxes."""
    tallies = [ClassTally([], []) for _ in CLASSES]
    matched = predicted = truth_total = 0
    for source in sources:
        folder = OUTPUT / "predictions" / split / source
        for path in sorted(folder.glob("*.npz")):
            boxes, classes, scores, (width, height) = detections(
                path, min_score, nms_iou, multi_label
            )
            label = dataset_root() / source / "labels" / split / f"{path.stem}.txt"
            truth, truth_classes = read_labels(label, width, height)
            for c in range(len(CLASSES)):
                mine, theirs = classes == c, truth_classes == c
                hits = match(boxes[mine], scores[mine], truth[theirs])
                tallies[c].add(scores[mine], hits, int(theirs.sum()))
                matched += int(hits[:, 0].sum())
                predicted += int(mine.sum())
                truth_total += int(theirs.sum())
    aps = np.array([tally.ap() for tally in tallies])  # [classes, thresholds]
    present = ~np.isnan(aps[:, 0])
    precision = matched / max(predicted, 1)
    recall = matched / max(truth_total, 1)
    return {
        "mAP50": round(float(aps[present, 0].mean()), 4),
        "mAP50-95": round(float(aps[present].mean()), 4),
        "precision50": round(precision, 4),
        "recall50": round(recall, 4),
        "f1_50": round(2 * precision * recall / max(precision + recall, 1e-9), 4),
        "mAP50-95_per_class": {
            name: round(float(aps[c].mean()), 4) for c, name in enumerate(CLASSES) if present[c]
        },
    }


def main() -> None:
    from docuvision.vision.layout import MIN_SCORE, NMS_IOU

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("predict")
    run.add_argument("--split", choices=("val", "test"), required=True)
    run.add_argument("--pages", type=int, help="random sample, split evenly across sources")
    run.add_argument("--threads", type=int, default=4)
    sub.add_parser("tune")
    sub.add_parser("score")
    args = parser.parse_args()

    if args.command == "predict":
        predict(args.split, args.pages, args.threads)
    elif args.command == "tune":
        print("val, F1 at IoU 0.5 of the boxes the backend keeps")
        print("| NMS IoU | score >= | precision | recall | F1 |\n|---|---|---|---|---|")
        for nms_iou in (0.3, 0.4, 0.5, 0.6, 0.7):
            for min_score in (0.15, 0.2, 0.25, 0.3, 0.4, 0.5):
                r = evaluate("val", SOURCES, min_score, nms_iou)
                cells = (nms_iou, min_score, r["precision50"], r["recall50"], r["f1_50"])
                print("| " + " | ".join(str(cell) for cell in cells) + " |", flush=True)
    else:
        report = {}
        for name, sources in (("all", SOURCES), *((s, (s,)) for s in SOURCES)):
            report[name] = {
                "single_label": evaluate("test", sources, KEEP_SCORE, NMS_IOU),
                f"single_label_at_score_{MIN_SCORE}": evaluate("test", sources, MIN_SCORE, NMS_IOU),
                "multi_label": evaluate(
                    "test", sources, KEEP_SCORE, ULTRALYTICS_NMS_IOU, multi_label=True
                ),
            }
            print(name, {k: v["mAP50-95"] for k, v in report[name].items()}, flush=True)
        timing = OUTPUT / "timing-test.json"
        if timing.is_file():
            report["timing"] = json.loads(timing.read_text(encoding="utf-8"))
        (OUTPUT / "layout-test.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

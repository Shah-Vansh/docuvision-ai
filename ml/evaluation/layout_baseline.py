"""Score IndicDLP's DocLayout-YOLO on our IndicDLP test labels, in our 11 classes.

    uv run python -m evaluation.layout_baseline <predictions dir>

The predictions come from evaluation/indicdlp_baseline_predict.py. Their 42 classes are
mapped to ours with the training-data rules (data_prep.indicdlp_yolo): a container (header
or footer band, list, sidebar, advertisement) is dropped when it holds a kept box scoring
at least STRONG, the text inside a dropped header/footer band becomes header/footer, and
page numbers go to header or footer by position. Scored like layout_eval: single label
(each candidate's best class) and multi-label (YOLOv10's top 300 candidate-class pairs,
how Ultralytics validation scores it). Writes outputs/phase-03/baseline-test.json.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from data_prep.indicdlp_yolo import KEPT_IN_BAND, inside
from data_prep.layout_classes import (
    CLASSES,
    INDICDLP,
    INDICDLP_CONTAINERS,
    INDICDLP_NAMES,
    INDICDLP_POSITIONAL,
)
from evaluation.layout_eval import OUTPUT, ClassTally, Detections, dataset_root, match, read_labels

STRONG = 0.2  # a container counts as holding a box only if that box scores this much
KEEP = 0.001  # Ultralytics validation confidence
TOP = 300  # YOLOv10's max_det


def map_page(
    boxes: NDArray[np.float64], ids: Sequence[int], scores: Sequence[float], height: float
) -> NDArray[np.int64]:
    """Our class id per detection (boxes x0 y0 x1 y1), or -1 to drop it."""
    names = [INDICDLP_NAMES[i] for i in ids]
    xywh = [(x0, y0, x1 - x0, y1 - y0) for x0, y0, x1, y1 in boxes]
    kept = [INDICDLP[name] is not None for name in names]
    strong = [kept[j] and scores[j] >= STRONG for j in range(len(names))]
    band: dict[int, str] = {}
    dropped = set()
    for i, name in enumerate(names):
        if not kept[i] or name not in INDICDLP_CONTAINERS:
            continue
        children = [
            j for j in range(len(names)) if j != i and strong[j] and inside(xywh[j], xywh[i])
        ]
        if not children:
            continue
        dropped.add(i)
        if name in ("header", "footer") and scores[i] >= STRONG:
            for j in children:
                if INDICDLP[names[j]] not in KEPT_IN_BAND:
                    band.setdefault(j, name)
    result = []
    for i, name in enumerate(names):
        target = INDICDLP[name]
        if target is None or i in dropped:
            result.append(-1)
            continue
        if i in band:
            target = band[i]
        elif target == INDICDLP_POSITIONAL:
            _, y, _, h = xywh[i]
            target = "header" if y + h / 2 < height / 2 else "footer"
        result.append(CLASSES.index(target))
    return np.array(result, dtype=np.int64)


def detections(path: Path, multi_label: bool, min_score: float) -> Detections:
    """(boxes, our classes, scores, page size) for one stored page."""
    data = np.load(path)
    raw = data["raw"]
    scale, pad_x, pad_y = data["letterbox"]
    width, height = (int(v) for v in data["size"])
    cx, cy, w, h = raw[:4]
    x0 = np.clip((cx - w / 2 - pad_x) / scale, 0, width)
    y0 = np.clip((cy - h / 2 - pad_y) / scale, 0, height)
    x1 = np.clip((cx + w / 2 - pad_x) / scale, 0, width)
    y1 = np.clip((cy + h / 2 - pad_y) / scale, 0, height)
    candidate_boxes = np.stack([x0, y0, x1, y1], axis=1).astype(np.float64)
    class_scores = raw[4:].T  # [candidates, 42]
    n = class_scores.shape[1]
    if multi_label:  # ops.v10postprocess: top (candidate, class) pairs
        flat = class_scores.reshape(-1)
        top = np.argsort(-flat, kind="stable")[:TOP]
        candidate, ids = top // n, top % n
        scores = flat[top].astype(np.float64)
    else:
        candidate = np.arange(len(class_scores))
        ids = class_scores.argmax(1)
        scores = class_scores.max(1).astype(np.float64)
    keep = scores >= min_score
    candidate, ids, scores = candidate[keep], ids[keep], scores[keep]
    boxes = candidate_boxes[candidate]
    classes = map_page(boxes, ids.tolist(), scores.tolist(), height)
    ok = classes >= 0
    candidate, boxes, classes, scores = candidate[ok], boxes[ok], classes[ok], scores[ok]
    # Two IndicDLP labels of one box that map to the same class count once (best score).
    seen: set[tuple[int, int]] = set()
    chosen = []
    for i in np.argsort(-scores, kind="stable"):
        key = (int(candidate[i]), int(classes[i]))
        if key not in seen:
            seen.add(key)
            chosen.append(i)
    index = np.array(chosen, dtype=np.int64)
    return boxes[index], classes[index], scores[index], (width, height)


def evaluate(folder: Path, multi_label: bool, min_score: float) -> dict[str, object]:
    tallies = [ClassTally([], []) for _ in CLASSES]
    matched = predicted = truth_total = 0
    files = sorted(folder.glob("*.npz"))
    for path in files:
        boxes, classes, scores, (width, height) = detections(path, multi_label, min_score)
        label = dataset_root() / "indicdlp" / "labels" / "test" / f"{path.stem}.txt"
        truth, truth_classes = read_labels(label, width, height)
        for c in range(len(CLASSES)):
            mine, theirs = classes == c, truth_classes == c
            hits = match(boxes[mine], scores[mine], truth[theirs])
            tallies[c].add(scores[mine], hits, int(theirs.sum()))
            matched += int(hits[:, 0].sum())
            predicted += int(mine.sum())
            truth_total += int(theirs.sum())
    aps = np.array([tally.ap() for tally in tallies])
    present = ~np.isnan(aps[:, 0])
    precision = matched / max(predicted, 1)
    recall = matched / max(truth_total, 1)
    return {
        "pages": len(files),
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
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("predictions", type=Path, help="folder of per-page .npz files")
    folder = parser.parse_args().predictions
    names = json.loads((folder.parent / "names.json").read_text(encoding="utf-8"))
    if [names[str(i)] for i in range(len(INDICDLP_NAMES))] != list(INDICDLP_NAMES):
        raise SystemExit("the model's class order differs from INDICDLP_NAMES")
    report: dict[str, object] = {"single_label": evaluate(folder, False, KEEP)}
    for score in (0.2, 0.25, 0.3, 0.4):
        report[f"single_label_at_score_{score}"] = evaluate(folder, False, score)
    report["multi_label"] = evaluate(folder, True, KEEP)
    timing = folder.parent / "timing.json"
    if timing.is_file():
        report["timing"] = json.loads(timing.read_text(encoding="utf-8"))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "baseline-test.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

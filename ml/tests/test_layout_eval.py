"""The COCO-style mAP used for the layout report."""

from pathlib import Path

import numpy as np
import pytest

from evaluation.layout_eval import average_precision, match, read_labels

TRUTH = np.array([[0, 0, 100, 100], [200, 200, 300, 300]], dtype=float)


def ap(pred: list[list[float]], scores: list[float], truth: np.ndarray = TRUTH) -> np.ndarray:
    boxes, values = np.array(pred, dtype=float).reshape(-1, 4), np.array(scores, dtype=float)
    return average_precision(match(boxes, values, truth), values, len(truth))


def test_perfect_predictions_score_one_at_every_threshold() -> None:
    assert ap([[0, 0, 100, 100], [200, 200, 300, 300]], [0.9, 0.8]) == pytest.approx(np.ones(10))


def test_a_low_scored_false_positive_does_not_lower_ap() -> None:
    result = ap([[0, 0, 100, 100], [200, 200, 300, 300], [500, 500, 600, 600]], [0.9, 0.8, 0.1])
    assert result == pytest.approx(np.ones(10))


def test_a_missed_box_halves_recall_and_ap() -> None:
    assert ap([[0, 0, 100, 100]], [0.9]) == pytest.approx(np.full(10, 0.5), abs=0.01)


def test_a_loose_box_counts_only_at_low_iou_thresholds() -> None:
    # IoU with the truth box is 100*80 / (100*100) = 0.8
    result = ap([[0, 0, 100, 80]], [0.9], TRUTH[:1])
    assert result[:7] == pytest.approx(np.ones(7))  # thresholds 0.50 .. 0.80
    assert result[7:] == pytest.approx(np.zeros(3))  # 0.85, 0.90, 0.95


def test_each_truth_box_matches_one_prediction() -> None:
    result = ap([[0, 0, 100, 100], [0, 0, 100, 100]], [0.9, 0.8], TRUTH[:1])
    assert result == pytest.approx(
        np.ones(10)
    )  # duplicate ranks after the hit: precision 1 at recall 1
    hits = match(np.array([[0, 0, 100, 100]] * 2, dtype=float), np.array([0.9, 0.8]), TRUTH[:1])
    assert hits[:, 0].tolist() == [True, False]


def test_read_labels_converts_yolo_lines_to_pixels(tmp_path: Path) -> None:
    label = tmp_path / "p.txt"
    label.write_text("4 0.5 0.25 0.2 0.1\n")

    boxes, classes = read_labels(label, 1000, 2000)

    assert boxes.tolist() == [[400.0, 400.0, 600.0, 600.0]]
    assert classes.tolist() == [4]

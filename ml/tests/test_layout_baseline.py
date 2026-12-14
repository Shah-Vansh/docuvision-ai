import numpy as np

from data_prep.layout_classes import CLASS_ID, INDICDLP_NAMES
from evaluation.layout_baseline import map_page

ID = {name: index for index, name in enumerate(INDICDLP_NAMES)}


def classes(boxes: list[list[float]], names: list[str], scores: list[float]) -> list[int]:
    return map_page(np.array(boxes, float), [ID[n] for n in names], scores, 1400).tolist()


def test_a_list_holding_a_confident_item_is_dropped_and_the_item_kept() -> None:
    boxes = [[0, 0, 500, 500], [10, 10, 400, 100]]
    got = classes(boxes, ["unordered-list", "paragraph"], [0.9, 0.5])
    assert got == [-1, CLASS_ID["paragraph"]]


def test_a_weak_box_inside_does_not_drop_the_list() -> None:
    boxes = [[0, 0, 500, 500], [10, 10, 400, 100]]
    got = classes(boxes, ["unordered-list", "paragraph"], [0.9, 0.05])
    assert got == [CLASS_ID["list-item"], CLASS_ID["paragraph"]]


def test_header_band_text_becomes_header_and_page_numbers_go_by_position() -> None:
    boxes = [[0, 0, 1000, 120], [20, 20, 600, 100], [900, 1300, 960, 1350]]
    got = classes(boxes, ["header", "headline", "page-number"], [0.8, 0.7, 0.6])
    assert got == [-1, CLASS_ID["header"], CLASS_ID["footer"]]


def test_dropped_labels_are_removed() -> None:
    assert classes([[0, 0, 100, 100]], ["table-of-contents"], [0.9]) == [-1]

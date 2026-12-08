"""IndicDLP -> our classes: mapping coverage, container and position rules, conversion."""

import io
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from data_prep.indicdlp_yolo import convert, page_classes
from data_prep.layout_classes import (
    CLASSES,
    INDICDLP,
    INDICDLP_NAMES,
    INDICDLP_POSITIONAL,
)

ID = {name: index for index, name in enumerate(INDICDLP_NAMES)}


def test_every_indicdlp_label_is_mapped_to_a_class_or_dropped() -> None:
    assert len(INDICDLP_NAMES) == 42
    assert set(INDICDLP) == set(INDICDLP_NAMES)
    targets = {t for t in INDICDLP.values() if t not in (None, INDICDLP_POSITIONAL)}
    assert targets == set(CLASSES)


def test_header_band_is_dropped_and_its_contents_become_header() -> None:
    boxes = [[0, 0, 1000, 80], [900, 10, 50, 30], [100, 10, 400, 40], [100, 200, 800, 300]]
    ids = [ID["header"], ID["page-number"], ID["section-title"], ID["section-title"]]

    assert page_classes(boxes, ids, 1400) == [None, "header", "header", "section-heading"]


def test_page_numbers_outside_a_band_go_by_position() -> None:
    boxes = [[500, 20, 30, 20], [500, 1350, 30, 20], [0, 0, 300, 60]]
    ids = [ID["page-number"], ID["page-number"], ID["flag"]]

    assert page_classes(boxes, ids, 1400) == ["header", "footer", "header"]


def test_list_containers_keep_their_items_and_leaf_lists_stay() -> None:
    boxes = [[50, 100, 900, 600], [80, 120, 800, 200], [80, 350, 800, 200], [50, 900, 900, 200]]
    ids = [ID["ordered-list"], ID["sub-ordered-list"], ID["sub-ordered-list"], ID["ordered-list"]]

    assert page_classes(boxes, ids, 1400) == [None, "list-item", "list-item", "list-item"]


def test_dropped_boxes_do_not_make_a_container() -> None:
    boxes = [[50, 100, 900, 300], [100, 150, 200, 20]]
    ids = [ID["ordered-list"], ID["placeholder-text"]]

    assert page_classes(boxes, ids, 1400) == ["list-item", None]


def page(name: str, bboxes: list[list[float]], ids: list[int]) -> dict:
    buffer = io.BytesIO()
    Image.new("RGB", (1000, 1400), "white").save(buffer, "PNG")
    return {
        "image": {"bytes": buffer.getvalue(), "path": name},
        "bboxes": bboxes,
        "category_ids": ids,
    }


def test_convert_writes_yolo_pages_per_split(tmp_path: Path) -> None:
    source = tmp_path / "subset"
    for split, name in (("train", "nv_hi_000001_0.png"), ("validation", "tb_gu_000002_0.png")):
        rows = [page(name, [[100, 200, 500, 100], [0, 0, 1000, 1400]], [ID["table"], ID["index"]])]
        (source / split).mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist(rows), source / split / "part.parquet")
    (source / "test").mkdir()
    out = tmp_path / "out"

    summary = convert(source, out)

    label = (out / "labels" / "train" / "nv_hi_000001_0.txt").read_text()
    assert label == "4 0.350000 0.178571 0.500000 0.071429\n"
    assert (out / "images" / "val" / "tb_gu_000002_0.png").is_file()
    assert summary["pages"] == {"train": 1, "val": 1, "test": 0}
    assert summary["dropped_boxes"]["train"] == 1
    assert summary["languages"]["val"] == {"gu": 1}


def test_footnotes_and_logos_in_a_footer_band_keep_their_class() -> None:
    boxes = [[0, 1200, 1000, 200], [50, 1220, 600, 60], [700, 1300, 80, 60], [480, 1360, 40, 20]]
    ids = [ID["footer"], ID["footnote"], ID["figure"], ID["page-number"]]

    assert page_classes(boxes, ids, 1400) == [None, "footnote", "figure", "footer"]

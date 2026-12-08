"""Layout dataset preparation: class mapping, COCO -> YOLO boxes, the DocLayNet converter."""

import io
import json
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from data_prep.doclaynet_coco import coco_members
from data_prep.doclaynet_yolo import convert, page_labels, yolo_line
from data_prep.layout_classes import CLASS_ID, CLASSES, DOCLAYNET


def test_every_doclaynet_label_maps_to_a_class() -> None:
    assert set(DOCLAYNET.values()) == set(CLASSES)
    assert len(CLASSES) == len(set(CLASSES))


def test_yolo_line_normalises_centre_and_size() -> None:
    line = yolo_line(CLASS_ID["table"], [100, 200, 300, 100], 1000, 1000)

    assert line == "4 0.250000 0.250000 0.300000 0.100000"


def test_yolo_line_clips_to_the_image_and_drops_slivers() -> None:
    clipped = yolo_line(0, [-50, 900, 150, 200], 1000, 1000)

    assert clipped == "0 0.050000 0.950000 0.100000 0.100000"
    assert yolo_line(0, [10, 10, 1.5, 300], 1000, 1000) is None
    assert yolo_line(0, [1200, 10, 50, 50], 1000, 1000) is None  # outside


def coco(*images: dict, annotations: list[dict]) -> dict:
    categories = [{"id": 7, "name": "Picture"}, {"id": 10, "name": "Text"}]
    return {"categories": categories, "images": list(images), "annotations": annotations}


def image(image_id: int, stem: str, precedence: int = 0) -> dict:
    return {
        "id": image_id,
        "file_name": f"{stem}.png",
        "width": 1000,
        "height": 1000,
        "precedence": precedence,
    }


def test_page_labels_use_the_primary_annotation_of_each_page() -> None:
    data = coco(
        image(1, "aaa", precedence=1),
        image(2, "aaa", precedence=0),
        image(3, "bbb"),
        annotations=[
            {"image_id": 1, "category_id": 10, "bbox": [0, 0, 100, 100]},  # second annotator
            {"image_id": 2, "category_id": 7, "bbox": [0, 0, 500, 500]},
            {"image_id": 3, "category_id": 10, "bbox": [100, 100, 200, 50]},
        ],
    )

    labels = page_labels(data)

    assert labels["aaa"] == ["5 0.250000 0.250000 0.500000 0.500000"]  # figure
    assert labels["bbb"] == ["2 0.200000 0.125000 0.200000 0.050000"]  # paragraph


def png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (20, 20), "white").save(buffer, "PNG")
    return buffer.getvalue()


def test_convert_writes_images_labels_and_data_yaml(tmp_path: Path) -> None:
    base = tmp_path / "base.zip"
    with zipfile.ZipFile(base, "w") as archive:
        for split, stem in (("train", "p1"), ("val", "p2"), ("test", "p3"), ("test", "p4")):
            archive.writestr(f"base_dataset/{split}/images/{stem}.png", png())
            archive.writestr(f"base_dataset/{split}/annotations/{stem}.json", "{}")
    coco_dir = tmp_path / "coco"
    coco_dir.mkdir()
    for split, stem in (("train", "p1"), ("val", "p2"), ("test", "p3")):  # p4 has no boxes
        data = coco(
            image(1, stem),
            annotations=[{"image_id": 1, "category_id": 7, "bbox": [0, 0, 500, 500]}],
        )
        (coco_dir / f"{split}.json").write_text(json.dumps(data), encoding="utf-8")
    out = tmp_path / "out"

    summary = convert(base, coco_dir, out)

    assert (out / "images" / "train" / "p1.png").read_bytes() == png()
    assert (out / "labels" / "val" / "p2.txt").read_text().startswith("5 ")
    assert summary["pages"] == {"train": 1, "val": 1, "test": 1}
    assert summary["missing_annotations"]["test"] == 1
    assert summary["boxes"]["train"] == {"figure": 1}
    data_yaml = (out / "data.yaml").read_text()
    assert "train: images/train" in data_yaml
    assert "  5: figure" in data_yaml


@pytest.mark.parametrize(
    ("name", "expected"),
    [("COCO/train.json", True), ("PNG/abc.png", False), ("README.json", False)],
)
def test_only_coco_json_members_are_fetched(name: str, expected: bool) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(name, "{}")
    with zipfile.ZipFile(buffer) as archive:
        assert bool(coco_members(archive)) is expected

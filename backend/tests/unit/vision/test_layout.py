"""Layout: letterbox, decoding + NMS, reading order, line assignment, page grouping."""

import numpy as np
import pytest
from PIL import Image

from docuvision.core.config import PROJECT_ROOT
from docuvision.pipeline.page import build_page_result
from docuvision.pipeline.schemas import Line
from docuvision.vision.layout import (
    LABELS,
    LayoutRegion,
    Letterbox,
    assign,
    decode,
    letterbox,
    reading_order,
)

MODEL = PROJECT_ROOT / "models" / "layout" / "model.onnx"


def test_letterbox_keeps_the_page_shape_and_centres_it() -> None:
    tensor, box = letterbox(Image.new("RGB", (2000, 1000), "white"), size=1024)

    assert tensor.shape == (1, 3, 1024, 1024)
    assert box == Letterbox(scale=0.512, pad_x=0, pad_y=256)
    assert tensor[0, 0, 0, 0] == pytest.approx(114 / 255)  # grey bar above the page
    assert tensor[0, 0, 512, 512] == pytest.approx(1.0)  # the white page


def candidates(*rows: tuple[float, float, float, float, int, float]) -> np.ndarray:
    """Model output [4 + classes, n] from (cx, cy, w, h, class, score) rows."""
    output = np.zeros((4 + len(LABELS), len(rows)), dtype=np.float32)
    for column, (cx, cy, w, h, label, score) in enumerate(rows):
        output[:4, column] = (cx, cy, w, h)
        output[4 + label, column] = score
    return output


def test_decode_maps_back_to_page_pixels_and_removes_duplicates() -> None:
    table, paragraph = LABELS.index("table"), LABELS.index("paragraph")
    output = candidates(
        (512, 500, 400, 100, table, 0.9),
        (515, 502, 400, 100, table, 0.6),  # same table again: removed by NMS
        (512, 502, 400, 100, paragraph, 0.5),  # other class at the same place: kept
        (512, 700, 400, 100, paragraph, 0.1),  # below the score threshold
    )
    box = Letterbox(scale=0.5, pad_x=0, pad_y=256)  # a 2048 x 1024 page

    regions = decode(output, box, (2048, 1024))

    assert [(r.label, r.bbox) for r in regions] == [
        ("table", (624, 388, 1424, 588)),
        ("paragraph", (624, 392, 1424, 592)),
    ]
    assert regions[0].score == pytest.approx(0.9)


def region(label: str, x0: int, y0: int, x1: int, y1: int) -> LayoutRegion:
    return LayoutRegion(label, (x0, y0, x1, y1), 0.9)


def test_reading_order_follows_columns_with_headers_first_and_footers_last() -> None:
    regions = [
        region("footer", 100, 1900, 900, 1950),
        region("paragraph", 550, 300, 1000, 900),  # right column
        region("title", 100, 100, 1000, 200),
        region("paragraph", 100, 300, 500, 600),  # left column, top
        region("header", 100, 20, 1000, 60),
        region("paragraph", 100, 650, 500, 900),  # left column, bottom
        region("footnote", 100, 1700, 900, 1800),
        region("table", 100, 1000, 1000, 1500),  # full width, below both columns
    ]

    order = [regions[i] for i in reading_order(regions)]

    assert [(r.label, r.bbox[0], r.bbox[1]) for r in order] == [
        ("header", 100, 20),
        ("title", 100, 100),
        ("paragraph", 100, 300),
        ("paragraph", 100, 650),
        ("paragraph", 550, 300),
        ("table", 100, 1000),
        ("footnote", 100, 1700),
        ("footer", 100, 1900),
    ]


def test_lines_go_to_the_region_covering_most_of_them() -> None:
    figure, caption = (0, 0, 1000, 1000), (100, 900, 900, 980)
    lines = [(150, 910, 800, 950), (100, 100, 400, 130), (0, 1200, 300, 1230)]

    assert assign(lines, [figure, caption]) == [1, 0, None]  # tie -> smaller region


def line(text: str, box: tuple[int, int, int, int]) -> Line:
    return Line(text=text, bbox=box, confidence=0.9, source="printed_ocr", script="latin")


def test_page_regions_follow_the_layout_and_keep_loose_lines() -> None:
    layout = [
        region("paragraph", 100, 300, 900, 500),
        region("title", 100, 100, 900, 200),
        region("figure", 100, 600, 900, 900),  # no text inside: kept anyway
        region("caption", 100, 950, 900, 1000),  # no text inside: dropped
    ]
    lines = [
        line("second", (110, 400, 800, 430)),
        line("Title", (110, 120, 600, 180)),
        line("first", (110, 310, 800, 340)),
        line("stray", (100, 1500, 400, 1530)),  # outside every region
    ]

    result = build_page_result(
        1, Image.new("RGB", (1000, 2000)), 200, lines, "ocr", kind_digital=False, layout=layout
    )

    assert [(r.id, r.label) for r in result.regions] == [
        ("r1", "title"),
        ("r2", "paragraph"),
        ("r3", "figure"),
        ("r4", "text"),
    ]
    assert [ln.text for ln in result.regions[1].lines] == ["first", "second"]
    assert result.regions[2].lines == []
    assert result.text == "Title\nfirst\nsecond\nstray"


def test_page_without_text_is_empty_but_keeps_figures() -> None:
    result = build_page_result(
        1,
        Image.new("RGB", (1000, 1000)),
        200,
        [],
        "ocr",
        kind_digital=False,
        layout=[region("figure", 10, 10, 900, 900)],
    )

    assert result.source == "empty"
    assert [r.label for r in result.regions] == ["figure"]


@pytest.mark.skipif(not MODEL.is_file(), reason="run python -m docuvision.inference.fetch")
def test_onnx_model_finds_a_table_on_a_drawn_page() -> None:
    from PIL import ImageDraw

    from docuvision.vision.layout import OnnxLayoutDetector

    page = Image.new("RGB", (1240, 1754), "white")
    draw = ImageDraw.Draw(page)
    for row in range(8):  # an 8 x 4 ruled grid
        for column in range(4):
            x, y = 150 + column * 235, 500 + row * 60
            draw.rectangle((x, y, x + 235, y + 60), outline="black", width=2)
            draw.text((x + 20, y + 20), f"cell {row}{column}", fill="black")

    regions = OnnxLayoutDetector(MODEL, threads=2).detect(page)

    assert any(r.label == "table" and r.bbox[1] < 520 and r.bbox[3] > 960 for r in regions)

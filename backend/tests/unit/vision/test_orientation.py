"""Orientation decisions with a fake model, and the headline (shirorekha) signal on
synthetic pages whose lines carry a continuous bar along the top, like Devanagari."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from docuvision.vision.orientation import (
    Rotation,
    detect_orientation,
    headline_position,
    model_input,
    turn_back,
)
from docuvision.vision.preprocess import PreprocessConfig, preprocess
from tests.files import text_page


def headline_page(size: tuple[int, int] = (1000, 1300)) -> Image.Image:
    """Word blocks hanging from a thick bar at the top of each line."""
    page = Image.new("L", size, 255)
    draw = ImageDraw.Draw(page)
    rng = np.random.default_rng(3)
    for top in range(120, size[1] - 150, 60):
        x = 90
        while x < size[0] - 160:
            width = int(rng.integers(60, 160))
            draw.rectangle((x, top, x + width, top + 5), fill=0)  # headline
            for stroke in range(x + 6, x + width - 4, 14):  # letters below it
                draw.rectangle((stroke, top + 5, stroke + 4, top + 26), fill=0)
            x += width + int(rng.integers(20, 32))
    return page.convert("RGB")


def shown_rotated(page: Image.Image, clockwise: int) -> Image.Image:
    return page.rotate(-clockwise, expand=True)


class FakeModel:
    """Answers from a script of (rotation, confidence) pairs, one per call."""

    def __init__(self, *answers: tuple[Rotation, float]) -> None:
        self._answers: Iterator[tuple[Rotation, float]] = iter(answers)
        self.calls = 0

    def predict(self, image: Image.Image) -> tuple[Rotation, float]:
        self.calls += 1
        return next(self._answers)


@pytest.mark.parametrize("clockwise", [0, 90, 180, 270])
def test_turn_back_undoes_a_clockwise_rotation(clockwise: int) -> None:
    page = text_page((300, 400))

    restored = turn_back(shown_rotated(page, clockwise), clockwise)

    assert np.array_equal(np.asarray(restored), np.asarray(page))


def test_headline_at_top_means_upright_and_at_bottom_means_upside_down() -> None:
    page = np.asarray(headline_page().convert("L"))

    assert headline_position(page) == ("top", 1.0)
    assert headline_position(np.rot90(page, 2)) == ("bottom", 1.0)


def test_latin_like_lines_have_no_headline() -> None:
    assert headline_position(np.asarray(text_page().convert("L"))) is None
    assert headline_position(np.full((500, 400), 255, np.uint8)) is None


def test_a_few_underlined_lines_are_not_a_headline() -> None:
    # Forms underline some answers; the bar sits at the bottom of those lines, which once
    # flipped upright English pages. Headlines must cover a large share of the lines.
    page = Image.new("L", (1000, 1300), 255)
    draw = ImageDraw.Draw(page)
    for index, top in enumerate(range(120, 1100, 60)):
        for stroke in range(90, 840, 14):
            draw.rectangle((stroke, top, stroke + 4, top + 21), fill=0)
        if index % 4 == 0:  # every fourth line is underlined
            draw.rectangle((90, top + 21, 844, top + 26), fill=0)

    assert headline_position(np.asarray(page)) is None


def test_small_text_is_not_judged_by_the_headline() -> None:
    # In 10-15 px Latin lines the baseline row is as dense as a headline.
    page = Image.new("L", (800, 1000), 255)
    draw = ImageDraw.Draw(page)
    for top in range(60, 900, 24):
        for stroke in range(60, 700, 6):
            draw.rectangle((stroke, top, stroke + 1, top + 9), fill=0)
        draw.rectangle((60, top + 9, 702, top + 11), fill=0)

    assert headline_position(np.asarray(page)) is None


def test_upright_page_stays_upright() -> None:
    decision = detect_orientation(text_page(), FakeModel((0, 0.95)))

    assert (decision.rotation, decision.method) == (0, "none")


def test_the_models_top_answer_is_used_without_a_confidence_bar() -> None:
    # The benchmark showed confidence bars rejected more right answers than wrong ones.
    assert detect_orientation(text_page(), FakeModel((180, 0.92))).rotation == 180
    assert detect_orientation(text_page(), FakeModel((180, 0.45))).rotation == 180


def test_sideways_page_is_turned_and_the_model_is_asked_again() -> None:
    model = FakeModel((90, 0.9), (180, 0.9))  # after turning: "still upside down"

    decision = detect_orientation(shown_rotated(text_page(), 90), model)

    assert model.calls == 2
    assert decision.rotation == 270  # 90 + 180
    assert decision.method == "model"


def test_low_confidence_sideways_answer_is_still_used() -> None:
    assert detect_orientation(text_page(), FakeModel((270, 0.4), (0, 0.4))).rotation == 270


def test_headline_overrides_the_model_on_devanagari_like_pages() -> None:
    upright = headline_page()

    # The real model calls upright Hindi "upside down"; the headline wins.
    kept = detect_orientation(upright, FakeModel((180, 0.87)))
    flipped = detect_orientation(shown_rotated(upright, 180), FakeModel((0, 0.9)))
    sideways = detect_orientation(shown_rotated(upright, 90), FakeModel((90, 0.8)))

    assert (kept.rotation, kept.method) == (0, "headline")
    assert (flipped.rotation, flipped.method) == (180, "headline")
    assert (sideways.rotation, sideways.method) == (90, "headline")


def test_headline_is_found_on_a_slightly_tilted_page() -> None:
    # Orientation runs before deskew; a 2 degree tilt smears the headline across rows.
    tilted = headline_page().rotate(2, expand=True, fillcolor="white")

    assert headline_position(np.asarray(tilted.convert("L"))) is None
    decision = detect_orientation(tilted, FakeModel((180, 0.9)))
    assert (decision.rotation, decision.method) == (0, "headline")


def test_model_input_matches_the_published_preprocessing() -> None:
    tensor = model_input(text_page((1240, 1754)))

    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == np.float32
    # White paper normalised with ImageNet statistics: (1 - 0.485) / 0.229 for red.
    assert float(tensor[0, 0].max()) == pytest.approx((1 - 0.485) / 0.229, abs=1e-4)


def test_preprocess_turns_the_page_and_records_the_rotation() -> None:
    page = text_page()

    result = preprocess(
        shown_rotated(page, 90),
        PreprocessConfig(steps=("orient",)),
        orientation_model=FakeModel((90, 0.95), (0, 0.95)),
    )

    assert result.applied == ["orient"]
    assert result.rotation == 90
    assert np.array_equal(np.asarray(result.image), np.asarray(page))
    assert "orient" in result.timings


def test_orient_step_requires_a_model() -> None:
    with pytest.raises(ValueError, match="orientation model"):
        preprocess(text_page(), PreprocessConfig(steps=("orient",)))


MODEL = Path(__file__).resolve().parents[4] / "models" / "doc-orientation" / "model.onnx"


@pytest.mark.models
@pytest.mark.skipif(not MODEL.is_file(), reason="run python -m docuvision.inference.fetch")
@pytest.mark.parametrize("clockwise", [0, 90, 180, 270])
def test_real_model_finds_every_rotation_of_a_headline_page(clockwise: int) -> None:
    from docuvision.vision.orientation import OnnxOrientationClassifier

    model = OnnxOrientationClassifier(MODEL, threads=2)

    decision = detect_orientation(shown_rotated(headline_page(), clockwise), model)

    assert decision.rotation == clockwise

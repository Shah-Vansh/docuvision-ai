"""Metrics, synthetic damage and dataset readers (tiny fake archives, no real data)."""

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from evaluation import degrade
from evaluation.datasets import load_funsd, load_mozhi_pages, load_sroie
from evaluation.metrics import cer, normalize, reading_order, word_f1
from evaluation.preprocess_benchmark import CONFIGS, PLAN, Results, report


def test_normalize_folds_case_and_whitespace() -> None:
    assert normalize("  Total\tAmount \n RS. ") == "total amount rs."


def test_cer() -> None:
    assert cer("total", "total") == 0.0
    assert cer("tota1", "total") == pytest.approx(0.2)
    assert cer("", "") == 0.0
    assert cer("x", "") == 1.0


def test_word_f1_ignores_order_but_counts_repeats() -> None:
    assert word_f1("amount total", "total amount") == 1.0
    assert word_f1("rs rs", "rs") == pytest.approx(2 / 3)
    assert word_f1("", "") == 1.0
    assert word_f1("abc", "xyz") == 0.0


def test_reading_order_groups_rows_then_left_to_right() -> None:
    lines = [
        ("4,500.00", (300.0, 102.0, 380.0, 120.0)),
        ("Total", (10.0, 100.0, 80.0, 118.0)),
        ("Invoice", (10.0, 10.0, 120.0, 30.0)),
    ]

    assert reading_order(lines) == "Invoice\nTotal 4,500.00"
    assert reading_order([]) == ""


def page() -> Image.Image:
    image = Image.new("RGB", (300, 400), "white")
    image.paste((0, 0, 0), (40, 40, 260, 60))
    return image


@pytest.mark.parametrize("name", list(degrade.DEGRADATIONS))
def test_degradations_are_deterministic(name: str) -> None:
    damage = degrade.DEGRADATIONS[name]

    first = damage(page(), np.random.default_rng(1))
    second = damage(page(), np.random.default_rng(1))

    assert np.array_equal(np.asarray(first), np.asarray(second))


def test_rotated_turns_by_a_quarter_and_photo_adds_a_dark_desk() -> None:
    assert degrade.rotated(page(), np.random.default_rng(0)).size in {(300, 400), (400, 300)}
    photo = np.asarray(degrade.photo(page(), np.random.default_rng(0)))
    assert photo.shape[0] > 400
    assert photo[0, 0].max() < 100  # corner shows the desk


def test_every_planned_config_exists() -> None:
    assert all(config in CONFIGS for configs in PLAN.values() for config in configs)
    assert set(PLAN) == set(degrade.DEGRADATIONS)


def png_bytes(size: tuple[int, int] = (60, 48)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, "white").save(buffer, format="JPEG")
    return buffer.getvalue()


def test_load_sroie(tmp_path: Path) -> None:
    archive = tmp_path / "sroie.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("SROIE/data/img/001.jpg", png_bytes((200, 300)))
        zf.writestr(
            "SROIE/data/box/001.csv",
            "10,20,110,20,110,40,10,40,TOTAL 4,500.00\n5,5,6,5,6,6,5,6,\n",
        )

    [sample] = load_sroie(archive, 5)

    assert sample.id == "sroie-001"
    assert sample.lines == [("TOTAL 4,500.00", (10.0, 20.0, 110.0, 40.0))]


def test_load_funsd(tmp_path: Path) -> None:
    archive = tmp_path / "funsd.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("dataset/testing_data/images/82.png", png_bytes((200, 300)))
        form = {
            "form": [{"text": "Date:", "box": [1, 2, 30, 12]}, {"text": " ", "box": [0, 0, 1, 1]}]
        }
        zf.writestr("dataset/testing_data/annotations/82.json", json.dumps(form))

    [sample] = load_funsd(archive, 5)

    assert sample.lines == [("Date:", (1.0, 2.0, 30.0, 12.0))]


def test_mozhi_words_are_laid_out_into_pages(tmp_path: Path) -> None:
    archive = tmp_path / "mozhi.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for line in range(3):
            for word in range(1, 4):
                zf.writestr(f"test/images/0001-0002_{line}_1_{word}.jpeg", png_bytes())

    pages = load_mozhi_pages(archive, "hi", 2, lines_per_page=3)

    assert [p.id for p in pages] == ["mozhi-hi-000", "mozhi-hi-001"]
    assert pages[0].image.size == (1240, 1754)
    assert pages[0].language == "hi"


def test_results_resume_and_report(tmp_path: Path) -> None:
    results = Results(tmp_path / "ocr.jsonl")
    record = {
        "key": "s|clean|none",
        "sample": "s",
        "source": "sroie",
        "damage": "clean",
        "config": "none",
        "word_f1": 0.9,
        "cer": 0.1,
        "timings": {"ocr": 1000},
    }
    results.add(record)

    assert "s|clean|none" in Results(tmp_path / "ocr.jsonl").done
    table = report(tmp_path)
    assert "| clean | none | 1 | 0.900 | 0.100 | 0 | 1000 |" in table

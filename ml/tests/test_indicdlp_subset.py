"""The subset logic on small local parquet files (no network)."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data_prep.indicdlp_subset import (
    KeyColumn,
    find_key_column,
    language_from_name,
    parse_key,
    subset_parquet,
)


@pytest.mark.parametrize(
    ("name", "lang"),
    [
        ("nv_gu_000112_0.png", "gu"),
        ("mg_hi_000344_1.jpg", "hi"),
        ("images/train/rp_en_001247_0.png", "en"),
        ("C:\\data\\ar_as_000253_0.png", "as"),
        ("random.png", None),
        (None, None),
    ],
)
def test_language_from_name(name: str | None, lang: str | None) -> None:
    assert language_from_name(name) == lang


def write_parquet(path: Path, names: list[str], row_group_size: int) -> pq.ParquetFile:
    table = pa.table(
        {
            "image": pa.array(
                [{"bytes": f"img-{n}".encode(), "path": n} for n in names],
                type=pa.struct([("bytes", pa.binary()), ("path", pa.string())]),
            ),
            "labels": pa.array([f"0 0.5 0.5 0.1 0.1 # {n}" for n in names]),
        }
    )
    pq.write_table(table, path, row_group_size=row_group_size)
    return pq.ParquetFile(path)


def test_finds_name_inside_image_struct(tmp_path: Path) -> None:
    source = write_parquet(tmp_path / "s.parquet", ["nv_gu_000001_0.png"], 10)

    assert find_key_column(source.schema_arrow) == KeyColumn(("image", "path"), False)


def test_prefers_an_explicit_language_column() -> None:
    schema = pa.schema([("file_name", pa.string()), ("language", pa.string())])

    assert find_key_column(schema) == KeyColumn(("language",), True)


def test_parse_key_spec() -> None:
    assert parse_key("image.path") == KeyColumn(("image", "path"), False)
    assert parse_key("lang:language") == KeyColumn(("language",), True)


def test_keeps_only_wanted_languages_and_skips_empty_row_groups(tmp_path: Path) -> None:
    names = [
        "nv_gu_000001_0.png",
        "nv_bn_000002_0.png",  # row group 1: one Gujarati, one Bengali
        "nv_ta_000003_0.png",
        "nv_ml_000004_0.png",  # row group 2: nothing wanted
        "mg_hi_000005_0.png",
        "mg_hi_000006_1.png",  # row group 3: two Hindi
    ]
    source = write_parquet(tmp_path / "s.parquet", names, row_group_size=2)
    target = tmp_path / "out" / "train" / "s.parquet"

    report = subset_parquet(source, target, KeyColumn(("image", "path"), False), {"hi", "gu"})

    assert report.rows == 6
    assert dict(report.kept) == {"gu": 1, "hi": 2}
    kept = pq.read_table(target)
    assert [row["path"] for row in kept.column("image").to_pylist()] == [
        "nv_gu_000001_0.png",
        "mg_hi_000005_0.png",
        "mg_hi_000006_1.png",
    ]
    assert kept.schema == source.schema_arrow  # same columns, images included
    assert not target.with_suffix(".part").exists()


def test_dry_run_writes_nothing(tmp_path: Path) -> None:
    source = write_parquet(tmp_path / "s.parquet", ["nv_gu_000001_0.png"], 10)
    target = tmp_path / "out" / "s.parquet"

    report = subset_parquet(
        source, target, KeyColumn(("image", "path"), False), {"gu"}, dry_run=True
    )

    assert dict(report.kept) == {"gu": 1}
    assert report.bytes_downloaded > 0
    assert not target.exists()


def test_file_without_matches_produces_no_output(tmp_path: Path) -> None:
    source = write_parquet(tmp_path / "s.parquet", ["nv_bn_000001_0.png"], 10)
    target = tmp_path / "out" / "s.parquet"

    report = subset_parquet(source, target, KeyColumn(("image", "path"), False), {"hi"})

    assert report.kept == {}
    assert not target.exists()


def test_sparse_row_groups_are_skipped_below_min_pages(tmp_path: Path) -> None:
    names = ["nv_gu_000001_0.png", "nv_bn_000002_0.png", "mg_hi_000005_0.png", "mg_hi_000006_1.png"]
    source = write_parquet(tmp_path / "s.parquet", names, row_group_size=2)
    target = tmp_path / "out" / "s.parquet"

    report = subset_parquet(
        source, target, KeyColumn(("image", "path"), False), {"hi", "gu"}, min_pages=2
    )

    assert dict(report.kept) == {"hi": 2}
    assert report.skipped_pages == 1
    assert [(group, pages) for group, pages, _ in report.groups] == [(0, 1), (1, 2)]
    kept = pq.read_table(target).column("image").to_pylist()
    assert [row["path"] for row in kept] == ["mg_hi_000005_0.png", "mg_hi_000006_1.png"]

"""Download only the Hindi and Gujarati pages of IndicDLP (layout dataset, MIT).

The full dataset is ~70 parquet files (~30 GB+ with images). This script reads the small
file-name column of each row group over HTTP range requests, and downloads the full
rows (with images) only for row groups that contain pages in the wanted languages.

Page names encode domain, language and number, e.g. "nv_gu_000112_0.png" (a Gujarati
novel page). If the dataset has an explicit language column, that is used instead.

Usage (from ml/, with HF_TOKEN in the root .env after accepting the dataset terms):
    uv run python -m data_prep.indicdlp_subset --inspect
    uv run python -m data_prep.indicdlp_subset --dry-run
    uv run python -m data_prep.indicdlp_subset --out D:/Dataset_project/indicdlp-hi-gu

Output: <out>/<split>/<source-file>.parquet (same columns as the source, filtered rows)
and <out>/manifest.json (dataset revision, counts, settings). Re-running skips files that
are already done, so an interrupted download resumes.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from dotenv import dotenv_values

REPO_ID = "IndicDLP/IndicDLP-dataset"
SPLITS = ("train", "validation", "test")
DEFAULT_LANGUAGES = ("hi", "gu")
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Columns that may hold the page name, in order of preference.
NAME_COLUMNS = ("file_name", "filename", "image_name", "image_id", "name", "id", "path")
LANGUAGE_COLUMNS = ("language", "lang", "language_code")
# <domain>_<language>_<number>... e.g. "nv_gu_000112_0.png" -> "gu"
NAME_PATTERN = re.compile(r"^[a-z]+_(?P<lang>[a-z]{2})_\d+")


# ------------------------------------------------------------------ pure helpers


def language_from_name(name: str | None) -> str | None:
    """Language code from a page name such as 'nv_gu_000112_0.png' (or a path to one)."""
    if not name:
        return None
    match = NAME_PATTERN.match(PurePosixPath(name.replace("\\", "/")).name.lower())
    return match.group("lang") if match else None


@dataclass(frozen=True)
class KeyColumn:
    """Where the language comes from: a language column, or a (possibly nested) name."""

    path: tuple[str, ...]  # ("file_name",) or ("image", "path")
    is_language: bool

    @property
    def leaf(self) -> str:
        """Dotted column path; reading only it skips sibling fields such as image bytes."""
        return ".".join(self.path)

    def describe(self) -> str:
        kind = "language column" if self.is_language else "page name"
        return f"{'.'.join(self.path)} ({kind})"


def find_key_column(schema: pa.Schema) -> KeyColumn:
    names = {name.lower(): name for name in schema.names}
    for candidate in LANGUAGE_COLUMNS:
        if candidate in names:
            return KeyColumn((names[candidate],), is_language=True)
    for candidate in NAME_COLUMNS:
        if candidate in names and pa.types.is_string(schema.field(names[candidate]).type):
            return KeyColumn((names[candidate],), is_language=False)
    # Hugging Face image features are structs of {bytes, path}.
    for field_ in schema:
        if pa.types.is_struct(field_.type):
            sub = {f.name for f in field_.type}
            if "path" in sub:
                return KeyColumn((field_.name, "path"), is_language=False)
    raise SystemExit(
        "Could not find a language or page-name column. Run with --inspect and pass --key-column."
    )


def key_values(table: pa.Table, key: KeyColumn) -> list[str | None]:
    column: pa.Array | pa.ChunkedArray = table.column(key.path[0])
    for name in key.path[1:]:
        column = pc.struct_field(column, name)
    return column.to_pylist()


def languages_of(table: pa.Table, key: KeyColumn) -> list[str | None]:
    values = key_values(table, key)
    if key.is_language:
        return [v.lower() if isinstance(v, str) else None for v in values]
    return [language_from_name(v) for v in values]


def filter_table(table: pa.Table, key: KeyColumn, wanted: set[str]) -> pa.Table:
    mask = pa.array([lang in wanted for lang in languages_of(table, key)])
    return table.filter(mask)


@dataclass
class FileReport:
    source: str
    rows: int = 0
    kept: Counter[str] = field(default_factory=Counter)
    bytes_downloaded: int = 0  # whole row groups (compressed): parquet cannot fetch single rows
    skipped_pages: int = 0  # wanted pages in row groups below min_pages
    groups: list[tuple[int, int, int]] = field(default_factory=list)  # (group, pages, bytes)


def subset_parquet(
    source: pq.ParquetFile,
    target: Path,
    key: KeyColumn,
    wanted: set[str],
    *,
    dry_run: bool = False,
    min_pages: int = 1,
) -> FileReport:
    """Copy the wanted rows of one parquet file, reading full data only where needed."""
    report = FileReport(source=str(target.name))
    writer: pq.ParquetWriter | None = None
    temp = target.with_suffix(".part")
    try:
        for index in range(source.num_row_groups):
            group_meta = source.metadata.row_group(index)
            keys = source.read_row_group(index, columns=[key.leaf])
            languages = languages_of(keys, key)
            report.rows += len(languages)
            matches = Counter(lang for lang in languages if lang in wanted)
            if not matches:
                continue
            pages = sum(matches.values())
            size = sum(
                group_meta.column(column).total_compressed_size
                for column in range(group_meta.num_columns)
            )
            report.groups.append((index, pages, size))
            if pages < min_pages:
                report.skipped_pages += pages
                continue
            report.kept.update(matches)
            report.bytes_downloaded += size
            if dry_run:
                continue
            rows = filter_table(source.read_row_group(index), key, wanted)
            if writer is None:
                target.parent.mkdir(parents=True, exist_ok=True)
                writer = pq.ParquetWriter(temp, rows.schema, compression="zstd")
            writer.write_table(rows)
    finally:
        if writer is not None:
            writer.close()
    if writer is not None:
        os.replace(temp, target)
    return report


# ------------------------------------------------------------------ network side


def hf_token() -> str | None:
    """HF_TOKEN from the environment, else from the project's single root .env."""
    return os.environ.get("HF_TOKEN") or dotenv_values(PROJECT_ROOT / ".env").get("HF_TOKEN")


def list_split_files(api: object, splits: list[str], token: str | None) -> dict[str, list[str]]:
    files = api.list_repo_files(REPO_ID, repo_type="dataset", token=token)  # type: ignore[attr-defined]
    result: dict[str, list[str]] = {}
    for split in splits:
        result[split] = sorted(
            f for f in files if f.startswith(f"data/{split}-") and f.endswith(".parquet")
        )
    return result


def open_remote(fs: object, repo_path: str) -> pq.ParquetFile:
    handle = fs.open(f"datasets/{REPO_ID}/{repo_path}", "rb")  # type: ignore[attr-defined]
    return pq.ParquetFile(handle)


def inspect(fs: object, path: str, key_override: str | None) -> None:
    source = open_remote(fs, path)
    meta = source.metadata
    print(f"File: {path}")
    print(f"Rows: {meta.num_rows}  Row groups: {meta.num_row_groups}")
    print("Schema:")
    print(source.schema_arrow)
    key = parse_key(key_override) if key_override else find_key_column(source.schema_arrow)
    print(f"\nLanguage taken from: {key.describe()}")
    sample = source.read_row_group(0, columns=[key.leaf])
    values = key_values(sample, key)
    print("First names:", values[:5])
    print("Languages in first row group:", dict(Counter(languages_of(sample, key))))


def parse_key(spec: str) -> KeyColumn:
    """'--key-column file_name' or 'image.path'; prefix 'lang:' for a language column."""
    is_language = spec.startswith("lang:")
    return KeyColumn(tuple(spec.removeprefix("lang:").split(".")), is_language=is_language)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, help="output folder (required unless --inspect)")
    parser.add_argument("--languages", nargs="+", default=list(DEFAULT_LANGUAGES))
    parser.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    parser.add_argument("--inspect", action="store_true", help="show the schema and exit")
    parser.add_argument("--dry-run", action="store_true", help="count matches, download nothing")
    parser.add_argument("--key-column", help="override, e.g. file_name, image.path, lang:language")
    parser.add_argument("--limit-files", type=int, help="process at most N files per split")
    parser.add_argument(
        "--min-pages",
        type=int,
        default=1,
        help="skip row groups with fewer wanted pages (each costs a whole ~16 MB group)",
    )
    parser.add_argument("--plan", type=Path, help="write per-row-group counts (JSON) here")
    args = parser.parse_args(argv)

    from huggingface_hub import HfApi, HfFileSystem  # imported late: network library

    token = hf_token()
    if not token:
        print("HF_TOKEN is not set (environment or root .env).", file=sys.stderr)
        return 2
    api = HfApi()
    fs = HfFileSystem(token=token)
    files = list_split_files(api, args.splits, token)

    if args.inspect:
        first = next((paths[0] for paths in files.values() if paths), None)
        if first is None:
            print("No parquet files found.", file=sys.stderr)
            return 1
        inspect(fs, first, args.key_column)
        return 0
    if args.out is None and not args.dry_run:
        parser.error("--out is required")

    wanted = set(args.languages)
    revision = api.dataset_info(REPO_ID, token=token).sha
    totals: Counter[str] = Counter()
    split_totals: dict[str, dict[str, int]] = {}
    downloaded = 0
    skipped = 0
    plan: list[dict[str, object]] = []
    out: Path | None = args.out
    for split, paths in files.items():
        split_counts: Counter[str] = Counter()
        for path in paths[: args.limit_files]:
            target = (out or Path(".")) / split / PurePosixPath(path).name
            if out and not args.dry_run and target.exists():
                print(f"skip (done) {path}")
                continue
            source = open_remote(fs, path)
            key = (
                parse_key(args.key_column)
                if args.key_column
                else find_key_column(source.schema_arrow)
            )
            report = subset_parquet(
                source, target, key, wanted, dry_run=args.dry_run, min_pages=args.min_pages
            )
            split_counts.update(report.kept)
            downloaded += report.bytes_downloaded
            skipped += report.skipped_pages
            plan.extend(
                {"split": split, "file": path, "group": g, "pages": n, "bytes": size}
                for g, n, size in report.groups
            )
            print(
                f"{path}: {report.rows} pages, kept {dict(report.kept)}, "
                f"skipped {report.skipped_pages}, {report.bytes_downloaded / 1e6:.0f} MB",
                flush=True,
            )
        split_totals[split] = dict(split_counts)
        totals.update(split_counts)

    verb = "would download" if args.dry_run else "downloaded"
    print(f"\nKept {dict(totals)} pages, skipped {skipped}; {verb} {downloaded / 1e9:.1f} GB.")
    if args.plan:
        args.plan.write_text(json.dumps(plan, indent=1), encoding="utf-8")
    if out and not args.dry_run:
        manifest = {
            "dataset": REPO_ID,
            "revision": revision,
            "languages": sorted(wanted),
            "splits": split_totals,
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "license": "MIT (see the dataset card)",
        }
        out.mkdir(parents=True, exist_ok=True)
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

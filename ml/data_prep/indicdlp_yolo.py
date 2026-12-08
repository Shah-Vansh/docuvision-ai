"""IndicDLP Hindi/Gujarati subset (parquet) -> YOLO detection dataset in our 11 classes.

Input is the output of data_prep.indicdlp_subset: <in>/<split>/*.parquet with columns
image {bytes, path}, bboxes (pixel [x, y, w, h]) and category_ids (0-41, INDICDLP_NAMES).

Label rules (data_prep.layout_classes.INDICDLP):
- A container box (header/footer band, list, question, sidebar, advertisement) that
  holds other kept boxes is dropped and its contents kept, so classes stay item-level.
- Text inside a dropped header/footer band becomes header/footer, as in DocLayNet;
  footnotes, figures, tables and formulas there keep their class.
- Page numbers, folios and mastheads outside a band: header in the top half, else footer.

Output (<out> = DATA_ROOT/processed/layout/indicdlp): images/<split>/, labels/<split>/,
data.yaml, manifest.json (as data_prep.doclaynet_yolo).

Usage (from ml/):
    uv run python -m data_prep.indicdlp_yolo
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import Any

import pyarrow.parquet as pq
from PIL import Image

from data_prep.doclaynet_yolo import class_counts, data_root, write_data_yaml, yolo_line
from data_prep.layout_classes import (
    CLASS_ID,
    CLASSES,
    INDICDLP,
    INDICDLP_CONTAINERS,
    INDICDLP_NAMES,
    INDICDLP_POSITIONAL,
)

SPLITS = {"train": "train", "validation": "val", "test": "test"}  # source -> ours
INSIDE = 0.9  # share of a box's area that must lie within a container
# Inside a header/footer band these keep their class (DocLayNet labels a footnote or a logo
# in the page margin as Footnote / Picture); the band's text becomes header/footer.
KEPT_IN_BAND = frozenset({"footnote", "figure", "table", "formula"})


def inside(child: Sequence[float], parent: Sequence[float]) -> bool:
    cx, cy, cw, ch = child
    px, py, pw, ph = parent
    area = cw * ch
    if area <= 0 or area >= pw * ph:
        return False
    ix = max(0.0, min(cx + cw, px + pw) - max(cx, px))
    iy = max(0.0, min(cy + ch, py + ph) - max(cy, py))
    return ix * iy >= INSIDE * area


def page_classes(
    bboxes: Sequence[Sequence[float]], ids: Sequence[int], height: float
) -> list[str | None]:
    """Our class name per box (None = dropped), applying the container and position rules."""
    names = [INDICDLP_NAMES[i] for i in ids]
    kept = [INDICDLP[name] is not None for name in names]
    band: dict[int, str] = {}
    for i, name in enumerate(names):
        if not kept[i] or name not in INDICDLP_CONTAINERS:
            continue
        children = [
            j for j in range(len(names)) if j != i and kept[j] and inside(bboxes[j], bboxes[i])
        ]
        if not children:
            continue
        kept[i] = False
        if name in ("header", "footer"):
            for j in children:
                if INDICDLP[names[j]] not in KEPT_IN_BAND:
                    band.setdefault(j, name)
    result: list[str | None] = []
    for i, name in enumerate(names):
        target = INDICDLP[name]
        if not kept[i]:
            result.append(None)
        elif i in band:
            result.append(band[i])
        elif target == INDICDLP_POSITIONAL:
            _, y, _, h = bboxes[i]
            result.append("header" if y + h / 2 < height / 2 else "footer")
        else:
            result.append(target)
    return result


def page_lines(
    bboxes: Sequence[Sequence[float]], ids: Sequence[int], width: float, height: float
) -> list[str]:
    lines = []
    for bbox, name in zip(bboxes, page_classes(bboxes, ids, height), strict=True):
        if name is None:
            continue
        line = yolo_line(CLASS_ID[name], list(bbox), width, height)
        if line is not None:
            lines.append(line)
    return lines


def image_size(data: bytes) -> tuple[str, int, int]:
    """(suffix, width, height) from the encoded image header."""
    with Image.open(BytesIO(data)) as image:
        suffix = {"PNG": ".png", "JPEG": ".jpg"}.get(image.format or "", ".png")
        return suffix, image.width, image.height


def convert(source: Path, out: Path) -> dict[str, Any]:
    summary: dict[str, Any] = {"pages": {}, "boxes": {}, "dropped_boxes": {}, "languages": {}}
    for source_split, split in SPLITS.items():
        image_dir, label_dir = out / "images" / split, out / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        counts: Counter[str] = Counter()
        languages: Counter[str] = Counter()
        pages = dropped = 0
        seen: set[str] = set()
        for path in sorted((source / source_split).glob("*.parquet")):
            parquet = pq.ParquetFile(path)
            for group in range(parquet.num_row_groups):
                for row in parquet.read_row_group(group).to_pylist():
                    data = row["image"]["bytes"]
                    stem = PurePosixPath(row["image"]["path"]).stem
                    suffix, width, height = image_size(data)
                    target = image_dir / f"{stem}{suffix}"
                    if stem in seen:
                        raise SystemExit(f"duplicate page name {stem} in {split}")
                    seen.add(stem)
                    lines = page_lines(row["bboxes"], row["category_ids"], width, height)
                    if not target.exists():  # re-runs only rewrite labels
                        target.write_bytes(data)
                    (label_dir / f"{stem}.txt").write_text(
                        "".join(f"{line}\n" for line in lines), encoding="utf-8"
                    )
                    counts.update(class_counts(lines))
                    languages[stem.split("_")[1]] += 1
                    dropped += len(row["bboxes"]) - len(lines)
                    pages += 1
        summary["pages"][split] = pages
        summary["boxes"][split] = dict(sorted(counts.items()))
        summary["dropped_boxes"][split] = dropped
        summary["languages"][split] = dict(sorted(languages.items()))
        print(f"{split}: {pages} pages, {sum(counts.values())} boxes, {dropped} dropped")
    write_data_yaml(out)
    return summary


def main() -> None:
    root = data_root()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=root / "indicdlp-hi-gu")
    parser.add_argument("--out", type=Path, default=root / "processed" / "layout" / "indicdlp")
    args = parser.parse_args()
    summary = convert(args.source, args.out)
    summary["classes"] = list(CLASSES)
    summary["source_manifest"] = json.loads(
        (args.source / "manifest.json").read_text(encoding="utf-8")
    )
    (args.out / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

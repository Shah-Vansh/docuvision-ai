"""DocLayNet-base pages + official DocLayNet boxes -> YOLO detection dataset.

Images come from DocLayNet-base (dataset_base.zip, 1025x1025 PNG, ~8K pages). Boxes come
from the official COCO files (data_prep.doclaynet_coco), matched by page hash, because the
base subset drops regions without text (most pictures and logos).

Output (<out> = DATA_ROOT/processed/layout/doclaynet):
    images/<split>/<page hash>.png
    labels/<split>/<page hash>.txt   one line per box: class cx cy w h (0-1, image-relative)
    data.yaml                        Ultralytics dataset file
    manifest.json                    sources, checksums, page and box counts per class

Usage (from ml/):
    uv run python -m data_prep.doclaynet_yolo
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path, PurePosixPath
from typing import Any

from dotenv import dotenv_values

from data_prep.layout_classes import CLASS_ID, CLASSES, DOCLAYNET

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLITS = {"train": "train", "val": "val", "test": "test"}  # base split -> COCO file
MIN_SIDE = 2.0  # pixels; thinner boxes are annotation slips


def data_root() -> Path:
    value = os.environ.get("DATA_ROOT") or dotenv_values(PROJECT_ROOT / ".env").get("DATA_ROOT")
    return Path(value or "D:/Dataset_project")


def yolo_line(class_id: int, bbox: list[float], width: float, height: float) -> str | None:
    """COCO [x, y, w, h] in pixels -> 'class cx cy w h' normalised, clipped to the image."""
    x, y, w, h = bbox
    left, top = max(0.0, x), max(0.0, y)
    right, bottom = min(width, x + w), min(height, y + h)
    if right - left < MIN_SIDE or bottom - top < MIN_SIDE:
        return None
    cx, cy = (left + right) / 2 / width, (top + bottom) / 2 / height
    w, h = (right - left) / width, (bottom - top) / height
    return f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def page_labels(coco: dict[str, Any]) -> dict[str, list[str]]:
    """Page hash -> YOLO label lines, using the primary annotation of each page."""
    names = {category["id"]: category["name"] for category in coco["categories"]}
    images: dict[int, dict[str, Any]] = {}
    chosen: dict[str, int] = {}  # page hash -> image id with the lowest precedence
    for image in coco["images"]:
        images[image["id"]] = image
        stem = PurePosixPath(image["file_name"]).stem
        best = chosen.get(stem)
        if best is None or image.get("precedence", 0) < images[best].get("precedence", 0):
            chosen[stem] = image["id"]
    wanted = {image_id: stem for stem, image_id in chosen.items()}
    labels: dict[str, list[str]] = {stem: [] for stem in chosen}
    for annotation in coco["annotations"]:
        stem = wanted.get(annotation["image_id"])
        if stem is None:
            continue
        image = images[annotation["image_id"]]
        class_id = CLASS_ID[DOCLAYNET[names[annotation["category_id"]]]]
        line = yolo_line(class_id, annotation["bbox"], image["width"], image["height"])
        if line is not None:
            labels[stem].append(line)
    return labels


def class_counts(lines: Iterable[str]) -> Counter[str]:
    return Counter(CLASSES[int(line.split()[0])] for line in lines)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_data_yaml(out: Path) -> None:
    names = "\n".join(f"  {index}: {name}" for index, name in enumerate(CLASSES))
    (out / "data.yaml").write_text(
        f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n{names}\n",
        encoding="utf-8",
    )


def convert(base_zip: Path, coco_dir: Path, out: Path) -> dict[str, Any]:
    summary: dict[str, Any] = {"pages": {}, "boxes": {}, "missing_annotations": {}}
    with zipfile.ZipFile(base_zip) as archive:
        by_split: dict[str, list[str]] = defaultdict(list)
        for name in archive.namelist():
            parts = PurePosixPath(name).parts
            if len(parts) == 4 and parts[2] == "images" and name.endswith(".png"):
                by_split[parts[1]].append(name)
        for split, coco_name in SPLITS.items():
            coco = json.loads((coco_dir / f"{coco_name}.json").read_text(encoding="utf-8"))
            labels = page_labels(coco)
            del coco
            image_dir, label_dir = out / "images" / split, out / "labels" / split
            image_dir.mkdir(parents=True, exist_ok=True)
            label_dir.mkdir(parents=True, exist_ok=True)
            counts: Counter[str] = Counter()
            missing = 0
            for name in sorted(by_split[split]):
                stem = PurePosixPath(name).stem
                if stem not in labels:
                    missing += 1
                    continue
                target = image_dir / f"{stem}.png"
                if not target.is_file():
                    target.write_bytes(archive.read(name))
                (label_dir / f"{stem}.txt").write_text(
                    "".join(f"{line}\n" for line in labels[stem]), encoding="utf-8"
                )
                counts.update(class_counts(labels[stem]))
            summary["pages"][split] = len(by_split[split]) - missing
            summary["boxes"][split] = dict(sorted(counts.items()))
            summary["missing_annotations"][split] = missing
            print(f"{split}: {summary['pages'][split]} pages, {sum(counts.values())} boxes")
    write_data_yaml(out)
    return summary


def main() -> None:
    root = data_root()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    base_zip = root / "doclaynet-base" / "dataset_base.zip"
    parser.add_argument("--base-zip", type=Path, default=base_zip)
    parser.add_argument("--coco", type=Path, default=root / "doclaynet-coco")
    parser.add_argument("--out", type=Path, default=root / "processed" / "layout" / "doclaynet")
    args = parser.parse_args()

    summary = convert(args.base_zip, args.coco, args.out)
    summary["classes"] = list(CLASSES)
    summary["sources"] = {
        args.base_zip.name: sha256(args.base_zip),
        **{f"coco/{split}.json": sha256(args.coco / f"{split}.json") for split in SPLITS.values()},
    }
    (args.out / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

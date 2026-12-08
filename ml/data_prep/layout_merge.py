"""Combine the converted layout sources into one Ultralytics dataset file.

Each source (data_prep.doclaynet_yolo, data_prep.indicdlp_yolo) writes its own
images/<split> and labels/<split> under DATA_ROOT/processed/layout/<source>. This writes
DATA_ROOT/processed/layout/data.yaml listing every source's folders per split, so one
training run sees all of them while each source can still be evaluated on its own.

Usage (from ml/):
    uv run python -m data_prep.layout_merge
"""

from __future__ import annotations

import argparse
from pathlib import Path

from data_prep.doclaynet_yolo import data_root
from data_prep.layout_classes import CLASSES

SOURCES = ("doclaynet", "indicdlp")
SPLITS = ("train", "val", "test")


def merged_yaml(root: Path, sources: tuple[str, ...] = SOURCES) -> str:
    """data.yaml text for the sources found under root (relative paths, path: root)."""
    found = [source for source in sources if (root / source / "images" / "train").is_dir()]
    if not found:
        raise SystemExit(f"no converted layout sources under {root}")
    lines = [f"path: {root.as_posix()}"]
    for split in SPLITS:
        folders = [
            f"{source}/images/{split}"
            for source in found
            if (root / source / "images" / split).is_dir()
        ]
        lines.append(f"{split}:")
        lines.extend(f"  - {folder}" for folder in folders)
    lines.append("names:")
    lines.extend(f"  {index}: {name}" for index, name in enumerate(CLASSES))
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=data_root() / "processed" / "layout")
    args = parser.parse_args()
    text = merged_yaml(args.root)
    (args.root / "data.yaml").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

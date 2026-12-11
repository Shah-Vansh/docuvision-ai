"""Build the Kaggle upload folder for layout training: smaller images, same labels.

Training runs at 1024 px, but IndicDLP pages are stored at scan resolution (median longest
side ~1,400 px, up to ~4,900 px) as PNG. Shrinking every page to at most 1280 px and saving
it as JPEG (quality 90) cuts the upload several times over and saves the Kaggle CPUs from
decoding large PNGs every epoch. Labels are normalised to the image, so they are copied
unchanged.

Output (<out> = DATA_ROOT/kaggle/docuvision-layout):
    <source>/images/<split>/*.jpg, <source>/labels/<split>/*.txt   for each source
    data.yaml          (data_prep.layout_merge, all sources)
    train_layout.py    (training/train_layout.py, so the dataset is self-contained)
    manifest.json      settings and page counts

Usage (from ml/):
    uv run python -m data_prep.layout_kaggle
Upload <out> as a private Kaggle dataset named docuvision-layout.
"""

from __future__ import annotations

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

from data_prep.doclaynet_yolo import data_root
from data_prep.layout_merge import SOURCES, SPLITS, merged_yaml

MAX_SIDE = 1280
QUALITY = 90
TRAINING_SCRIPT = Path(__file__).resolve().parents[1] / "training" / "train_layout.py"


def compact_image(source: Path, target: Path, max_side: int = MAX_SIDE) -> None:
    with Image.open(source) as image:
        page = image.convert("RGB")
    scale = max_side / max(page.size)
    if scale < 1:
        size = (round(page.width * scale), round(page.height * scale))
        page = page.resize(size, Image.Resampling.LANCZOS)
    # Write then rename: a build stopped mid-file must not leave a truncated image that a
    # re-run would skip as done (this happened once; Ultralytics then dropped the page).
    partial = target.with_suffix(".part")
    page.save(partial, "JPEG", quality=QUALITY)
    partial.replace(target)


def _job(paths: tuple[Path, Path]) -> None:
    source, target = paths
    if not target.exists():
        compact_image(source, target)


def build(layout: Path, out: Path, workers: int = 2) -> dict[str, dict[str, int]]:
    pages: dict[str, dict[str, int]] = {}
    for source in SOURCES:
        if not (layout / source / "images").is_dir():
            continue
        pages[source] = {}
        for split in SPLITS:
            images = sorted((layout / source / "images" / split).glob("*"))
            image_dir = out / source / "images" / split
            label_dir = out / source / "labels" / split
            image_dir.mkdir(parents=True, exist_ok=True)
            label_dir.mkdir(parents=True, exist_ok=True)
            jobs = [(path, image_dir / f"{path.stem}.jpg") for path in images]
            with ProcessPoolExecutor(workers) as pool:
                list(pool.map(_job, jobs, chunksize=64))
            for path in images:
                label = layout / source / "labels" / split / f"{path.stem}.txt"
                shutil.copyfile(label, label_dir / label.name)
            pages[source][split] = len(images)
            print(f"{source}/{split}: {len(images)} pages", flush=True)
    yaml = merged_yaml(out).replace(f"path: {out.as_posix()}", "path: .")
    (out / "data.yaml").write_text(yaml, encoding="utf-8")
    shutil.copyfile(TRAINING_SCRIPT, out / TRAINING_SCRIPT.name)
    return pages


def main() -> None:
    root = data_root()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--layout", type=Path, default=root / "processed" / "layout")
    parser.add_argument("--out", type=Path, default=root / "kaggle" / "docuvision-layout")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    pages = build(args.layout, args.out, args.workers)
    manifest = {"max_side": MAX_SIDE, "jpeg_quality": QUALITY, "pages": pages}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

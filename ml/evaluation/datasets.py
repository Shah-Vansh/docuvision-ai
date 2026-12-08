"""Evaluation samples read straight from the downloaded archives (no extraction needed).

- SROIE (ICDAR 2019): scanned receipts with line text. English.
- FUNSD: scanned forms with entity text. English. Test split only.
- Mozhi (IIIT-H): printed word images from scanned Hindi and Gujarati books. Words are laid
  out into pages, giving realistic Indic pages for orientation tests (no page text truth).
"""

import io
import json
import random
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

Box = tuple[float, float, float, float]


@dataclass
class Sample:
    id: str
    source: str  # sroie | funsd | mozhi-hi | mozhi-gu
    language: str  # en | hi | gu
    image: Image.Image
    lines: list[tuple[str, Box]] = field(default_factory=list)  # ground truth, may be empty


def _pick(names: list[str], count: int, seed: int) -> list[str]:
    """A seeded shuffle, then the first `count`: a smaller run uses a prefix of a larger one."""
    shuffled = sorted(names)
    random.Random(seed).shuffle(shuffled)
    return shuffled[:count]


def load_sroie(archive: Path, count: int, seed: int = 0) -> list[Sample]:
    with zipfile.ZipFile(archive) as zf:
        images = [n for n in zf.namelist() if "/data/img/" in n and n.endswith(".jpg")]
        samples = []
        for name in _pick(images, count, seed):
            stem = Path(name).stem
            box_name = name.replace("/data/img/", "/data/box/").replace(".jpg", ".csv")
            lines: list[tuple[str, Box]] = []
            for row in zf.read(box_name).decode("utf-8", "replace").splitlines():
                parts = row.split(",", 8)
                if len(parts) < 9 or not parts[8].strip():
                    continue
                xs = [float(v) for v in parts[0:8:2]]
                ys = [float(v) for v in parts[1:8:2]]
                lines.append((parts[8].strip(), (min(xs), min(ys), max(xs), max(ys))))
            image = Image.open(io.BytesIO(zf.read(name))).convert("RGB")
            samples.append(Sample(f"sroie-{stem}", "sroie", "en", image, lines))
    return samples


def load_funsd(archive: Path, count: int, seed: int = 0) -> list[Sample]:
    with zipfile.ZipFile(archive) as zf:
        images = [
            n
            for n in zf.namelist()
            if n.startswith("dataset/testing_data/images/") and n.endswith(".png")
        ]
        samples = []
        for name in _pick(images, count, seed):
            stem = Path(name).stem
            annotation = json.loads(zf.read(f"dataset/testing_data/annotations/{stem}.json"))
            lines: list[tuple[str, Box]] = [
                (entity["text"].strip(), tuple(float(v) for v in entity["box"]))  # type: ignore[misc]
                for entity in annotation["form"]
                if entity["text"].strip()
            ]
            image = Image.open(io.BytesIO(zf.read(name))).convert("RGB")
            samples.append(Sample(f"funsd-{stem}", "funsd", "en", image, lines))
    return samples


def load_mozhi_pages(
    archive: Path, language: str, count: int, seed: int = 0, lines_per_page: int = 22
) -> list[Sample]:
    """Rebuild text lines from word images (names: <book-page>_<..>_<word index>.jpeg) and
    stack them on white pages about A4-shaped at ~200 DPI."""
    with zipfile.ZipFile(archive) as zf:
        words = [n for n in zf.namelist() if "/images/" in n and n.endswith((".jpeg", ".jpg"))]
        by_line: dict[str, list[str]] = defaultdict(list)
        for name in words:
            line_id, index = Path(name).stem.rsplit("_", 1)
            if index.isdigit():
                by_line[line_id].append(name)
        line_ids = sorted(lid for lid, names in by_line.items() if len(names) >= 3)
        rng = random.Random(seed)
        samples = []
        for page_number in range(count):
            chosen = rng.sample(line_ids, lines_per_page)
            page = Image.new("RGB", (1240, 1754), "white")
            y = 110
            for line_id in chosen:
                x = 90
                for name in sorted(
                    by_line[line_id], key=lambda n: int(Path(n).stem.rsplit("_", 1)[1])
                ):
                    word = Image.open(io.BytesIO(zf.read(name))).convert("RGB")
                    if word.height != 48:
                        word = word.resize((max(1, round(word.width * 48 / word.height)), 48))
                    if x + word.width > 1150:
                        break
                    page.paste(word, (x, y))
                    x += word.width + 16
                y += 70
            samples.append(
                Sample(f"mozhi-{language}-{page_number:03d}", f"mozhi-{language}", language, page)
            )
    return samples

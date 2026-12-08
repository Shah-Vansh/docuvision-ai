"""Phase 2 benchmark: does each preprocessing step improve OCR, and what does it cost?

Studies (each writes JSON lines to --out and skips work already recorded, so it resumes):

    ocr          OCR word F1 / CER / time for preprocessing configs on damaged English pages
    orientation  rotation accuracy, model alone vs model + headline check, en / hi / gu
    perspective  how often the perspective step fires on flat scans vs photos
    report       aggregate the results into Markdown tables

Run from ml/ (datasets under DATA_ROOT, model fetched with docuvision.inference.fetch):

    uv run python -m evaluation.preprocess_benchmark ocr --pages 8
    uv run python -m evaluation.preprocess_benchmark orientation --pages 30 --split val
    uv run python -m evaluation.preprocess_benchmark orientation --pages 30 --split test
    uv run python -m evaluation.preprocess_benchmark perspective --pages 30
    uv run python -m evaluation.preprocess_benchmark report
"""

import argparse
import json
import os
import statistics
import time
import zlib
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from docuvision.core.config import PreprocessStep
from docuvision.inference.registry import verified_weights
from docuvision.ocr.engine import RapidOcrEngine
from docuvision.vision.orientation import OnnxOrientationClassifier, detect_orientation
from docuvision.vision.perspective import find_page_quad
from docuvision.vision.preprocess import PreprocessConfig, preprocess, to_gray
from dotenv import dotenv_values

from evaluation import degrade
from evaluation.datasets import Sample, load_funsd, load_mozhi_pages, load_sroie
from evaluation.metrics import cer, reading_order, word_f1

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = PROJECT_ROOT / "ml" / "outputs" / "phase-02"

ORIENT_DESKEW: tuple[PreprocessStep, ...] = ("orient", "deskew")
CONFIGS: dict[str, tuple[PreprocessStep, ...]] = {
    "none": (),
    "deskew": ("deskew",),
    "orient+deskew": ORIENT_DESKEW,
    "perspective+orient+deskew": ("perspective", *ORIENT_DESKEW),
    "orient+deskew+denoise": (*ORIENT_DESKEW, "denoise"),
    "orient+deskew+contrast": (*ORIENT_DESKEW, "contrast"),
    "orient+deskew+binarize": (*ORIENT_DESKEW, "binarize"),
}
# Each step is tried on clean pages (does it hurt?) and on the damage it targets.
PLAN: dict[str, list[str]] = {
    "clean": list(CONFIGS),
    "skew": ["none", "deskew", "orient+deskew"],
    "rotated": ["none", "orient+deskew"],
    "noise": ["none", "orient+deskew", "orient+deskew+denoise", "orient+deskew+binarize"],
    "low_contrast": [
        "none",
        "orient+deskew",
        "orient+deskew+contrast",
        "orient+deskew+binarize",
    ],
    "photo": ["none", "orient+deskew", "perspective+orient+deskew"],
}


def data_root() -> Path:
    value = os.environ.get("DATA_ROOT") or dotenv_values(PROJECT_ROOT / ".env").get("DATA_ROOT")
    return Path(value or "D:/Dataset_project")


def models_root() -> Path:
    value = os.environ.get("MODELS_ROOT") or dotenv_values(PROJECT_ROOT / ".env").get("MODELS_ROOT")
    path = Path(value or "models")
    return path if path.is_absolute() else PROJECT_ROOT / path


def english_samples(pages: int) -> list[Sample]:
    root = data_root()
    return [
        *load_sroie(root / "sroie" / "ICDAR-2019-SROIE-master.zip", pages, seed=2),
        *load_funsd(root / "funsd" / "dataset.zip", pages, seed=2),
    ]


def orientation_model() -> OnnxOrientationClassifier:
    _, path = verified_weights(models_root(), "doc-orientation")
    return OnnxOrientationClassifier(path, threads=4)


def seeded(*parts: str) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32("|".join(parts).encode()))


class Results:
    """Append-only JSON lines keyed by `key`, so an interrupted run resumes."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.done = {json.loads(line)["key"] for line in self._lines()}

    def _lines(self) -> Iterator[str]:
        if self.path.exists():
            yield from (line for line in self.path.read_text(encoding="utf-8").splitlines() if line)

    def add(self, record: dict[str, object]) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.done.add(str(record["key"]))

    def records(self) -> list[dict[str, object]]:
        return [json.loads(line) for line in self._lines()]


# ---------------------------------------------------------------- studies


def run_ocr(out: Path, pages: int) -> None:
    results = Results(out / "ocr.jsonl")
    ocr = RapidOcrEngine(threads=4)
    model = orientation_model()
    samples = english_samples(pages)
    total = sum(len(configs) for configs in PLAN.values()) * len(samples)
    count = 0
    for sample in samples:
        reference = reading_order(sample.lines)
        for damage, configs in PLAN.items():
            damaged = degrade.DEGRADATIONS[damage](sample.image, seeded(sample.id, damage))
            for config_name in configs:
                count += 1
                key = f"{sample.id}|{damage}|{config_name}"
                if key in results.done:
                    continue
                config = PreprocessConfig(steps=CONFIGS[config_name])
                prepared = preprocess(damaged, config, orientation_model=model)
                start = time.perf_counter()
                lines = ocr.recognize(prepared.ocr_image)
                ocr_ms = round((time.perf_counter() - start) * 1000)
                predicted = reading_order([(line.text, line.box) for line in lines])
                record: dict[str, object] = {
                    "key": key,
                    "sample": sample.id,
                    "source": sample.source,
                    "damage": damage,
                    "config": config_name,
                    "applied": prepared.applied,
                    "rotation": prepared.rotation,
                    "deskew_angle": prepared.deskew_angle,
                    "word_f1": round(word_f1(predicted, reference), 4),
                    "cer": round(cer(predicted, reference), 4),
                    "timings": {**prepared.timings, "ocr": ocr_ms},
                }
                results.add(record)
                print(f"[{count}/{total}] {key} f1={record['word_f1']}", flush=True)


def run_orientation(out: Path, pages: int, split: str = "test") -> None:
    """`val` pages tune thresholds; `test` pages are only used for the reported numbers."""
    results = Results(out / f"orientation-{split}.jsonl")
    model = orientation_model()
    root = data_root()
    english = (
        english_samples(pages // 2)
        if split == "test"
        else load_sroie(root / "sroie" / "ICDAR-2019-SROIE-master.zip", pages, seed=7)
    )
    samples = [
        *english,
        *load_mozhi_pages(root / "mozhi-hindi" / f"{split}.zip", "hi", pages, seed=5),
        *load_mozhi_pages(root / "mozhi-gujarati" / f"{split}.zip", "gu", pages, seed=5),
    ]
    for sample in samples:
        for clockwise in (0, 90, 180, 270):
            key = f"{sample.id}|{clockwise}"
            if key in results.done:
                continue
            rng = seeded(sample.id, str(clockwise))
            tilt = float(rng.uniform(-2, 2))  # real scans are never perfectly square
            shown = sample.image.rotate(tilt, expand=True, fillcolor="white").rotate(
                -clockwise, expand=True
            )
            start = time.perf_counter()
            label, confidence = model.predict(shown)
            model_ms = (time.perf_counter() - start) * 1000
            start = time.perf_counter()
            decision = detect_orientation(shown, model)
            combined_ms = (time.perf_counter() - start) * 1000
            results.add(
                {
                    "key": key,
                    "sample": sample.id,
                    "language": sample.language,
                    "truth": clockwise,
                    "model": label,
                    "model_confidence": round(confidence, 3),
                    "combined": decision.rotation,
                    "method": decision.method,
                    "model_ms": round(model_ms, 1),
                    "combined_ms": round(combined_ms, 1),
                }
            )
        print(f"orientation {sample.id} done", flush=True)


def run_perspective(out: Path, pages: int) -> None:
    results = Results(out / "perspective.jsonl")
    for sample in english_samples(pages):
        for damage in ("clean", "noise", "low_contrast", "photo"):
            key = f"{sample.id}|{damage}"
            if key in results.done:
                continue
            image = degrade.DEGRADATIONS[damage](sample.image, seeded(sample.id, damage))
            start = time.perf_counter()
            quad = find_page_quad(to_gray(np.asarray(image)))
            results.add(
                {
                    "key": key,
                    "sample": sample.id,
                    "source": sample.source,
                    "damage": damage,
                    "fired": quad is not None,
                    "ms": round((time.perf_counter() - start) * 1000, 1),
                }
            )


# ---------------------------------------------------------------- report


def _mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else float("nan")


def report(out: Path) -> str:
    sections = []
    ocr_records = Results(out / "ocr.jsonl").records()
    if ocr_records:
        grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
        for record in ocr_records:
            grouped[(str(record["damage"]), str(record["config"]))].append(record)
        rows = [
            "| Damage | Config | Pages | Word F1 | CER | Pre ms (median) | OCR ms (median) |",
            "|---|---|---|---|---|---|---|",
        ]
        for damage, configs in PLAN.items():
            for config in configs:
                items = grouped.get((damage, config), [])
                if not items:
                    continue
                pre = [sum(v for k, v in r["timings"].items() if k != "ocr") for r in items]  # type: ignore[union-attr]
                rows.append(
                    f"| {damage} | {config} | {len(items)} "
                    f"| {_mean([float(r['word_f1']) for r in items]):.3f} "  # type: ignore[arg-type]
                    f"| {_mean([float(r['cer']) for r in items]):.3f} "  # type: ignore[arg-type]
                    f"| {statistics.median(pre):.0f} "
                    f"| {statistics.median([float(r['timings']['ocr']) for r in items]):.0f} |"  # type: ignore[index]
                )
        steps: dict[str, list[float]] = defaultdict(list)
        for record in ocr_records:
            for step, ms in record["timings"].items():  # type: ignore[union-attr]
                steps[step].append(float(ms))
        step_rows = ["| Step | Runs | Mean ms | Median ms |", "|---|---|---|---|"]
        for step, values in sorted(steps.items()):
            step_rows.append(
                f"| {step} | {len(values)} | {_mean(values):.0f} "
                f"| {statistics.median(values):.0f} |"
            )
        sections.append("### OCR by damage and preprocessing\n\n" + "\n".join(rows))
        sections.append("### Time per step\n\n" + "\n".join(step_rows))

    orientation = Results(out / "orientation-test.jsonl").records()
    if orientation:
        rows = [
            "| Language | Pages x rotations | Model alone | Model + headline | Headline used |",
            "|---|---|---|---|---|",
        ]
        by_language: dict[str, list[dict[str, object]]] = defaultdict(list)
        for record in orientation:
            by_language[str(record["language"])].append(record)
        for language in ("en", "hi", "gu"):
            items = by_language.get(language, [])
            if not items:
                continue
            model_ok = _mean([float(r["model"] == r["truth"]) for r in items])
            combined_ok = _mean([float(r["combined"] == r["truth"]) for r in items])
            headline = _mean([float(r["method"] == "headline") for r in items])
            rows.append(
                f"| {language} | {len(items)} | {model_ok:.1%} | {combined_ok:.1%} "
                f"| {headline:.0%} |"
            )
        confusion = ["| Language | Truth | Wrong answers (combined) |", "|---|---|---|"]
        for language, items in sorted(by_language.items()):
            for truth in (0, 90, 180, 270):
                wrong = [
                    r["combined"] for r in items if r["truth"] == truth and r["combined"] != truth
                ]
                if wrong:
                    confusion.append(
                        f"| {language} | {truth} | {len(wrong)} ({sorted(set(wrong))}) |"
                    )
        times = [float(r["combined_ms"]) for r in orientation]
        sections.append(
            "### Orientation accuracy\n\n"
            + "\n".join(rows)
            + f"\n\nMedian time (combined): {statistics.median(times):.0f} ms\n\n"
            + "\n".join(confusion)
        )

    perspective = Results(out / "perspective.jsonl").records()
    if perspective:
        rows = ["| Damage | Pages | Fired | Median ms |", "|---|---|---|---|"]
        for damage in ("clean", "noise", "low_contrast", "photo"):
            items = [r for r in perspective if r["damage"] == damage]
            for source in ("sroie", "funsd"):
                part = [r for r in items if r["source"] == source]
                if part:
                    rows.append(
                        f"| {damage} ({source}) | {len(part)} "
                        f"| {_mean([float(bool(r['fired'])) for r in part]):.0%} "
                        f"| {statistics.median([float(r['ms']) for r in part]):.0f} |"
                    )
        sections.append("### Perspective step: how often it fires\n\n" + "\n".join(rows))
    return "\n\n".join(sections) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 2 preprocessing benchmark")
    parser.add_argument("study", choices=["ocr", "orientation", "perspective", "report"])
    parser.add_argument("--pages", type=int, default=15, help="pages per dataset")
    parser.add_argument("--split", choices=["val", "test"], default="test", help="orientation")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    if args.study == "ocr":
        run_ocr(args.out, args.pages)
    elif args.study == "orientation":
        run_orientation(args.out, args.pages, args.split)
    elif args.study == "perspective":
        run_perspective(args.out, args.pages)
    else:
        print(report(args.out), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Train the layout detector (YOLO26) on a Kaggle or Colab GPU, then test and export it.

Standalone on purpose: copy this one file next to the uploaded dataset; it needs only
ultralytics (which brings torch). Steps:

1. Read <data>/data.yaml (written by data_prep.layout_merge) and point it at <data>.
2. Train (or resume) with document-friendly augmentation: no flips or rotation, since
   reading order and text direction are part of what the classes mean.
3. Evaluate best.pt on the test split, merged and per source (doclaynet, indicdlp).
4. Export best.pt to ONNX for the backend (CPU, ONNX Runtime).

Kaggle notebook (GPU T4 or P100, internet on, dataset attached):
    !pip install -q ultralytics==8.4.230
    !python /kaggle/input/docuvision-layout/train_layout.py \
        --data /kaggle/input/docuvision-layout --out /kaggle/working/layout

Resume after a session ends (attach the previous run's output as a dataset):
    !python train_layout.py --data ... --out ... --resume /kaggle/input/<run>/train/weights/last.pt

Only test and export weights that are already trained (about 20 minutes):
    !python train_layout.py --data ... --out ... --weights /kaggle/input/<run>/train/weights/best.pt

Kaggle stops a run at 12 hours and then keeps no test results, so training stops at 10
hours by default: Ultralytics checks the time limit only at the end of an epoch (~17 min
each on a T4 at 1024 px, batch 6), then validates best.pt again, and testing plus export
need another ~20 minutes. The first run used 11 hours and was cut off during testing.
"""

from __future__ import annotations

import argparse
import json
import platform
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SPLIT_KEYS = ("train", "val", "test")
# Ultralytics defaults, minus geometry that changes a page's meaning.
AUGMENT: dict[str, float | int] = {
    "fliplr": 0.0,  # mirrored text is not a page
    "flipud": 0.0,
    "degrees": 0.0,  # pages are already levelled by preprocessing
    "mosaic": 1.0,
    "close_mosaic": 10,
    "scale": 0.3,
    "translate": 0.05,
    "hsv_h": 0.0,  # scans and photos vary in light and contrast, not hue
}


def point_yaml_at(text: str, root: Path) -> str:
    """Replace the data.yaml 'path:' line so relative folders resolve under root."""
    replaced, count = re.subn(r"(?m)^path:.*$", f"path: {root.as_posix()}", text)
    if count != 1:
        raise SystemExit("data.yaml must have exactly one 'path:' line")
    return replaced


def split_folders(text: str) -> dict[str, list[str]]:
    """The '- folder' entries under train/val/test in a data.yaml written by layout_merge."""
    folders: dict[str, list[str]] = {}
    current: str | None = None
    for line in text.splitlines():
        key = line.rstrip(":").strip()
        if not line.startswith(" ") and line.endswith(":") and key in SPLIT_KEYS:
            current = key
            folders[current] = []
        elif current and line.strip().startswith("- "):
            folders[current].append(line.strip()[2:])
        elif not line.startswith(" "):
            current = None
    return folders


def source_yaml(text: str, source: str) -> str:
    """A copy of data.yaml whose test split holds only one source's folder."""
    lines, current = [], None
    for line in text.splitlines():
        if not line.startswith(" ") and line.endswith(":"):
            current = line.rstrip(":")
        if current == "test" and line.strip().startswith("- ") and f"{source}/" not in line:
            continue
        lines.append(line)
    return "\n".join(lines) + "\n"


def metrics_of(result: Any) -> dict[str, Any]:
    names = result.names
    per_class = {
        names[int(index)]: round(float(result.box.maps[int(index)]), 4)
        for index in result.box.ap_class_index
    }
    return {
        "mAP50": round(float(result.box.map50), 4),
        "mAP50-95": round(float(result.box.map), 4),
        "precision": round(float(result.box.mp), 4),
        "recall": round(float(result.box.mr), 4),
        "mAP50-95_per_class": per_class,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True, help="folder holding data.yaml")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="yolo26s.pt")
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--hours", type=float, default=10.0, help="stop in time to test + export")
    parser.add_argument("--batch", type=int, default=-1, help="-1 = fit to GPU memory")
    parser.add_argument("--resume", type=Path, help="last.pt of an interrupted run")
    parser.add_argument("--weights", type=Path, help="skip training: test and export these")
    args = parser.parse_args()

    import torch
    import ultralytics
    from ultralytics import YOLO

    args.out.mkdir(parents=True, exist_ok=True)
    text = point_yaml_at((args.data / "data.yaml").read_text(encoding="utf-8"), args.data)
    data_yaml = args.out / "data.yaml"
    data_yaml.write_text(text, encoding="utf-8")

    if args.weights:
        # Copy into the writable output: export writes the .onnx next to the weights, and
        # Kaggle inputs are read-only.
        best = args.out / "best.pt"
        best.write_bytes(args.weights.read_bytes())
    elif args.resume:
        model = YOLO(str(args.resume))
        model.train(resume=True)
    else:
        model = YOLO(args.model)
        model.train(
            data=str(data_yaml),
            imgsz=args.imgsz,
            epochs=args.epochs,
            time=args.hours,
            batch=args.batch,
            patience=15,
            seed=0,
            deterministic=True,
            workers=4,
            project=str(args.out),
            name="train",
            exist_ok=True,
            plots=True,
            **AUGMENT,
        )
    if not args.weights:
        best = args.out / "train" / "weights" / "best.pt"
    model = YOLO(str(best))
    report: dict[str, Any] = {"test": {}}
    common = {"imgsz": args.imgsz, "split": "test", "project": str(args.out), "plots": False}
    report["test"]["all"] = metrics_of(model.val(data=str(data_yaml), name="test-all", **common))
    for folder in split_folders(text).get("test", []):
        source = folder.split("/")[0]
        path = args.out / f"data-{source}.yaml"
        path.write_text(source_yaml(text, source), encoding="utf-8")
        result = model.val(data=str(path), name=f"test-{source}", **common)
        report["test"][source] = metrics_of(result)

    onnx = model.export(format="onnx", imgsz=args.imgsz, dynamic=False, simplify=True)
    report["onnx"] = str(onnx)
    report["weights"] = str(args.weights or best)
    report["run"] = {
        "model": args.model,
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "augment": AUGMENT,
        "ultralytics": ultralytics.__version__,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "python": platform.python_version(),
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["test"], indent=2))


if __name__ == "__main__":
    main()

"""Run IndicDLP's DocLayout-YOLO model on our IndicDLP test pages (Phase 3 baseline).

Standalone: it needs the `doclayout-yolo` package, which is not an ml dependency, so it
runs in its own throwaway environment (see ml/README.md):

    python indicdlp_baseline_predict.py <checkpoint.pt> <images dir> <out dir> [threads]

For each page it stores <out dir>/<page>.npz with the raw output of the model's one-to-one
head: raw [46, 300] (cx cy w h in input pixels, then 42 class scores, the 300 candidates
with the highest score), letterbox (scale, pad_x, pad_y) and size (width, height). Pages
already done are skipped. evaluation.layout_baseline scores the result.
"""

import json
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from doclayout_yolo import YOLOv10

SIZE = 1024  # the model's training size
TOP = 300  # YOLOv10's max_det


def letterbox(path: Path) -> tuple[torch.Tensor, tuple[float, int, int], tuple[int, int]]:
    """Ultralytics letterbox: fit inside SIZE, centre on grey 114, RGB 0-1, NCHW."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    h, w = bgr.shape[:2]
    scale = min(SIZE / w, SIZE / h)
    nw, nh = round(w * scale), round(h * scale)
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_x, pad_y = (SIZE - nw) // 2, (SIZE - nh) // 2
    canvas = np.full((SIZE, SIZE, 3), 114, np.uint8)
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    tensor = torch.from_numpy(canvas[:, :, ::-1].transpose(2, 0, 1).copy()).float()[None] / 255
    return tensor, (scale, pad_x, pad_y), (w, h)


def main() -> None:
    checkpoint, images, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    torch.set_num_threads(int(sys.argv[4]) if len(sys.argv) > 4 else 4)
    out.mkdir(parents=True, exist_ok=True)
    model = YOLOv10(str(checkpoint)).model.float().eval()
    head = model.model[-1]

    def one2one(x: list[torch.Tensor]) -> dict[str, torch.Tensor]:
        # Inference uses only the one-to-one head; skip the one-to-many (training) head.
        return {"one2one": head.inference(head.forward_feat(x, head.one2one_cv2, head.one2one_cv3))}

    head.forward = one2one
    (out.parent / "names.json").write_text(json.dumps(model.names), encoding="utf-8")

    todo = sorted(images.glob("*.jpg"))
    times = []
    for count, path in enumerate(todo, 1):
        target = out / f"{path.stem}.npz"
        if target.is_file():
            continue
        started = time.perf_counter()
        tensor, box, size = letterbox(path)
        with torch.inference_mode():
            result = model(tensor)["one2one"]
        raw = (result[0] if isinstance(result, (list, tuple)) else result)[0]  # [46, anchors]
        top = torch.topk(raw[4:].amax(0), TOP).indices
        times.append(time.perf_counter() - started)
        np.savez_compressed(
            target,
            raw=raw[:, top].numpy().astype(np.float32),
            letterbox=np.array(box),
            size=np.array(size),
        )
        if count % 50 == 0:
            print(f"{count}/{len(todo)} pages, median {statistics.median(times):.2f} s", flush=True)
    if times:
        timing = {"pages": len(times), "median_s": statistics.median(times)}
        (out.parent / "timing.json").write_text(json.dumps(timing), encoding="utf-8")
        print(timing, flush=True)


if __name__ == "__main__":
    main()

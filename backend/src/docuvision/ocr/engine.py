"""OCR engine interface and the baseline RapidOCR (PP-OCR on ONNX Runtime) implementation."""

import threading
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from PIL import Image

from docuvision.pipeline.schemas import Box


@dataclass(frozen=True, slots=True)
class OcrLine:
    text: str
    box: Box
    confidence: float


class OcrEngine(Protocol):
    name: str

    def recognize(self, image: Image.Image) -> list[OcrLine]:
        """Detect and read text lines in an RGB image. Blocking and CPU-heavy."""
        ...


class RapidOcrEngine:
    """PP-OCR detection + recognition with the models bundled in the rapidocr wheel.

    Models load on first use, so starting the worker stays fast and a worker that only
    sees digital PDFs never loads them.
    """

    name = "rapidocr"

    def __init__(self, threads: int) -> None:
        self._threads = threads
        self._engine: Any = None
        self._lock = threading.Lock()

    def _load(self) -> Any:
        with self._lock:
            if self._engine is None:
                from rapidocr import RapidOCR  # heavy import, deferred on purpose

                self._engine = RapidOCR(
                    params={
                        "Global.log_level": "warning",
                        # Cap threads so OCR does not starve the API and database.
                        "EngineConfig.onnxruntime.intra_op_num_threads": self._threads,
                        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
                    }
                )
            return self._engine

    def recognize(self, image: Image.Image) -> list[OcrLine]:
        output = self._load()(np.asarray(image.convert("RGB")))
        if output.boxes is None or output.txts is None or output.scores is None:
            return []
        lines = []
        for quad, text, score in zip(output.boxes, output.txts, output.scores, strict=True):
            if not text.strip():
                continue
            xs, ys = quad[:, 0], quad[:, 1]
            box = (int(xs.min()), int(ys.min()), int(np.ceil(xs.max())), int(np.ceil(ys.max())))
            lines.append(OcrLine(text=text.strip(), box=box, confidence=float(score)))
        return lines

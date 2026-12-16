"""
Phase 3: the OCR engine behind a provider-independent interface.

    get_provider(cfg) -> OcrProvider        built once per engine name, only when first needed, then reused
    read_with_timeout(provider, rgb, secs)  one page, bounded in time

A provider turns an RGB page (numpy array) into text elements -- text exactly as the engine read it, its confidence
and a box. Nothing here corrects, normalises or interprets text. Another engine is added by writing one class with a
`read` method and registering it in _PROVIDERS; nothing else changes.

Not the shared document_agent.ocr.get_engine(): that returns the first engine ever built whatever name is asked for.
"""

from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as _Timeout
from dataclasses import dataclass
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Element:
    """One detected text element, in the pixels of the image that was read."""

    text: str
    confidence: float
    x0: float
    y0: float
    x1: float
    y1: float


class OcrProvider(Protocol):
    name: str

    def read(self, rgb: np.ndarray) -> list[Element]: ...


class OcrUnavailable(RuntimeError):
    """The engine could not be initialised (not installed, models missing, bad configuration)."""


class OcrTimeout(RuntimeError):
    """One page took longer than the configured time."""


def _box(poly) -> tuple[float, float, float, float]:
    xs, ys = [float(p[0]) for p in poly], [float(p[1]) for p in poly]
    return min(xs), min(ys), max(xs), max(ys)


class PaddleProvider:
    """PaddleOCR 3.x. Phase 2 already oriented, deskewed and flattened the page, so the engine's own document
    orientation / unwarping / text-line orientation modules are switched off."""

    name = "paddleocr"

    def __init__(self, cfg: dict) -> None:
        try:
            from paddleocr import PaddleOCR

            options = {
                "lang": cfg.get("language", "en"),
                "use_doc_orientation_classify": False,
                "use_doc_unwarping": False,
                "use_textline_orientation": False,
                # the longest side the detector sees: its default (~960 px) shrinks a statement page too far
                "text_det_limit_side_len": int(cfg.get("det_limit_side", 2000)),
                "text_det_limit_type": "max",
            }
            if cfg.get("model_dir"):
                options["text_detection_model_dir"] = str(cfg["model_dir"])
            self._ocr = PaddleOCR(**options)
        except Exception as exc:  # noqa: BLE001
            raise OcrUnavailable(f"PaddleOCR could not be initialised ({type(exc).__name__}).") from exc
        self._lock = threading.Lock()            # one predictor: never used by two threads at once

    def read(self, rgb: np.ndarray) -> list[Element]:
        with self._lock:
            results = self._ocr.predict(rgb[:, :, ::-1].copy())          # BGR, as the rest of the project feeds OCR
        out: list[Element] = []
        for result in results or []:
            texts, scores = result.get("rec_texts") or [], result.get("rec_scores") or []
            polys = result.get("rec_polys")
            if polys is None:
                polys = result.get("dt_polys")
            for text, score, poly in zip(texts, scores, polys if polys is not None else []):
                out.append(Element(str(text), float(score), *_box(poly)))
        return out


class RapidProvider:
    """RapidOCR (PP-OCR models on ONNX), the engine the rest of the project already runs. A fallback provider."""

    name = "rapidocr"

    def __init__(self, cfg: dict) -> None:
        try:
            from app.agents.document_agent.ocr import RapidOCREngine

            self._engine = RapidOCREngine()
        except Exception as exc:  # noqa: BLE001
            raise OcrUnavailable(f"RapidOCR could not be initialised ({type(exc).__name__}).") from exc

    def read(self, rgb: np.ndarray) -> list[Element]:
        tokens, _ = self._engine.read_array(rgb[:, :, ::-1].copy(), upright=True)
        return [Element(t.text, float(t.confidence), t.x0, t.y0, t.x1, t.y1) for t in tokens]


_PROVIDERS: dict[str, type] = {"paddleocr": PaddleProvider, "rapidocr": RapidProvider}
_CACHE: dict[str, OcrProvider] = {}
_LOCK = threading.Lock()
_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bank-ocr")


def get_provider(cfg: dict) -> OcrProvider:
    """The configured provider, initialised on first use and reused for every later page and request."""
    name = str(cfg.get("engine") or "paddleocr").strip().lower()
    with _LOCK:
        if name not in _CACHE:
            if name not in _PROVIDERS:
                raise OcrUnavailable(f"Unknown OCR engine '{name}'. Available: {sorted(_PROVIDERS)}.")
            _CACHE[name] = _PROVIDERS[name](cfg)
            logger.info("OCR provider initialised: %s", name)
        return _CACHE[name]


def read_with_timeout(provider: OcrProvider, rgb: np.ndarray, seconds: float) -> list[Element]:
    """LIMIT: a timed-out call cannot be killed; it finishes in the background and the next page waits for it."""
    future = _POOL.submit(provider.read, rgb)
    try:
        return future.result(timeout=seconds)
    except _Timeout:
        raise OcrTimeout(f"OCR did not finish within {seconds:g} s.") from None


def reset() -> None:
    """Forget cached providers (tests)."""
    with _LOCK:
        _CACHE.clear()

"""Is the holder's PHOTOGRAPH printed on this card? Presence only -- no matching (2026-12-15, owner's PAN element
table: "Photograph -- Mandatory (18+ cards)"; missing -> manual review).

YuNet (OpenCV model zoo, MIT licence, 230 KB, assets/face_detection_yunet_2023mar.onnx) through cv2.FaceDetectorYN:
a few tens of ms on a card-sized image. Tunables in documents.yaml (photo_presence). Any failure to load or run the
detector answers None ("not judged") -- never a missing photo."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

import numpy as np

_MODEL = Path(__file__).with_name("assets") / "face_detection_yunet_2023mar.onnx"
_LOCAL = threading.local()
#: the image as given first, then turned (cv2 rotate codes 0 = 90 cw, 1 = 180, 2 = 90 ccw)
_TURNS = (None, 0, 1, 2)


def _cfg() -> dict[str, Any]:
    try:
        from app.agents.verification.rules import _rules_section

        return dict(_rules_section().get("photo_presence") or {})
    except Exception:  # noqa: BLE001 - defaults below
        return {}


def _detector(score: float):
    """one detector per thread (FaceDetectorYN keeps per-call input size state)"""
    import cv2

    det = getattr(_LOCAL, "det", None)
    if det is None:
        path = os.getenv("DOCUMENT_FACE_MODEL") or str(_MODEL)
        det = cv2.FaceDetectorYN.create(path, "", (320, 320), score, 0.3, 50)
        _LOCAL.det = det
    det.setScoreThreshold(score)
    return det


def _prepare(image, cv2, longest: float):
    bgr = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    scale = min(1.0, longest / max(bgr.shape[:2]))
    return cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else bgr


def face_present(image) -> bool | None:
    """True: a face is printed / shown; False: none found; None: the detector could not run."""
    try:
        import cv2

        cfg = _cfg()
        rgb = np.asarray(image.convert("RGB")) if hasattr(image, "convert") else np.asarray(image)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        longest = float(cfg.get("max_side", 960))
        scale = min(1.0, longest / max(bgr.shape[:2]))
        if scale < 1:
            bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        det = _detector(float(cfg.get("min_score", 0.6)))
        # a card photographed sideways or upside down: the printed photo turns with it. A card tilted ~45 degrees
        # defeats the detector, so the straightened card is tried last.
        from app.agents.document_agent.preprocess import tilt_correct

        pil = image if hasattr(image, "convert") else None
        straight = tilt_correct(pil) if pil is not None else None
        for base in (bgr, None if straight is None or straight is pil else _prepare(straight, cv2, longest)):
            if base is None:
                continue
            for turn in _TURNS:
                img = base if turn is None else cv2.rotate(base, turn)
                det.setInputSize((img.shape[1], img.shape[0]))
                _n, faces = det.detect(img)
                if faces is not None and len(faces):
                    return True
        return False
    except Exception:  # noqa: BLE001 - not judged
        return None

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


def _found(det, bgr) -> bool:
    """A face in this image, as given or turned (a card photographed sideways or upside down turns its photo)."""
    import cv2

    for turn in _TURNS:
        img = bgr if turn is None else cv2.rotate(bgr, turn)
        det.setInputSize((img.shape[1], img.shape[0]))
        _n, faces = det.detect(img)
        if faces is not None and len(faces):
            return True
    return False


def _fit(bgr, longest: float):
    """Shrunk so its longer side is `longest`; a small piece is ENLARGED to it (a tiny printed photo grows)."""
    import cv2

    scale = longest / max(bgr.shape[:2])
    if abs(scale - 1.0) < 0.05:
        return bgr
    return cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)


def face_present(image) -> bool | None:
    """True: a face is printed / shown; False: none found; None: the detector could not run.

    THE PHOTO CAN BE ANYWHERE AND SMALL (2026-12-17: a card held at an angle in a bigger photo -- its photograph was
    ~40 px once the whole image was shrunk to 960 px, "photo missing" on a card with a clear photograph). When the
    whole image shows no face it is looked at again in nine overlapping pieces (a 3 x 3 grid, each half the width and
    height), each brought to the same size: a small photograph in any corner, left or right, is then large enough.
    Each piece is also tried at four turns, so a sideways card is covered too. quarter_look: false turns it off."""
    try:
        import cv2

        cfg = _cfg()
        rgb = np.asarray(image.convert("RGB")) if hasattr(image, "convert") else np.asarray(image)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        longest = float(cfg.get("max_side", 960))
        det = _detector(float(cfg.get("min_score", 0.6)))
        whole = bgr if max(bgr.shape[:2]) <= longest else _fit(bgr, longest)
        if _found(det, whole):
            return True
        # A FAINT / DARK PRINTED PHOTOGRAPH (2026-12-18, a photocopy-like PAN): the detector finds it SMALLER (0.15
        # at 640 px, 0.81 at 480 px). Upright only -- a turned read at these sizes took a fingertip for a face.
        # Measured: 98 documents with no face, false 'face' 1 -> 1; 81 real PANs, photo found 53 -> 55.
        for side in cfg.get("small_sides", [480, 320]) or []:
            if float(side) < max(bgr.shape[:2]):
                small = _fit(bgr, float(side))
                det.setInputSize((small.shape[1], small.shape[0]))
                _n, faces = det.detect(small)
                if faces is not None and len(faces):
                    return True
        if not cfg.get("quarter_look", True):
            return False
        h, w = bgr.shape[:2]
        th, tw = max(1, h // 2), max(1, w // 2)
        piece_side = float(cfg.get("piece_side", 640))
        for y0 in (0, (h - th) // 2, h - th):
            for x0 in (0, (w - tw) // 2, w - tw):
                if _found(det, _fit(bgr[y0:y0 + th, x0:x0 + tw], piece_side)):
                    return True
        return False
    except Exception:  # noqa: BLE001 - not judged
        return None

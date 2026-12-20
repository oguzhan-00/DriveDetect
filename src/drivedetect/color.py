from __future__ import annotations
from collections import Counter
import cv2
import numpy as np
from .geometry import BBox, clip_bbox

_HUE_BINS = (
    (10, "red"), (22, "orange"), (35, "yellow"), (85, "green"),
    (100, "cyan"), (131, "blue"), (160, "purple"), (172, "pink"), (180, "red"),
)

def classify_hsv(h: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    names = np.empty(h.shape, dtype=object)
    chromatic = (s >= 70) & (v >= 60)
    for lo_hi, name in zip(zip((0,) + tuple(b for b, _ in _HUE_BINS[:-1]), (b for b, _ in _HUE_BINS)),
                           (n for _, n in _HUE_BINS)):
        lo, hi = lo_hi
        names[chromatic & (h >= lo) & (h < hi)] = name
    names[~chromatic & (v < 60)] = "black"
    names[~chromatic & (v >= 60) & (s < 70) & (v >= 190)] = "white"
    names[~chromatic & (v >= 60) & (s < 70) & (v < 190)] = "gray"
    names[~chromatic & (s >= 70) & (v >= 60)] = "gray"  # unreachable guard
    return names


def dominant_color(frame_bgr: np.ndarray, bbox: BBox, core: float = 0.6) -> str:
    h_img, w_img = frame_bgr.shape[:2]
    clipped = clip_bbox(bbox, w_img, h_img)
    if clipped is None:
        return "unknown"
    x, y, w, h = clipped
    dx, dy = int(w * (1 - core) / 2), int(h * (1 - core) / 2)
    roi = frame_bgr[y + dy: y + h - dy, x + dx: x + w - dx]
    if roi.size == 0:
        return "unknown"
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    names = classify_hsv(hsv[..., 0], hsv[..., 1], hsv[..., 2])
    counts = Counter(n for n in names.ravel().tolist() if n is not None)
    return counts.most_common(1)[0][0] if counts else "unknown"


_SIG_BINS = (18, 4, 4)   


def color_signature(frame_bgr: np.ndarray, bbox: BBox, core: float = 0.6):

    h_img, w_img = frame_bgr.shape[:2]
    clipped = clip_bbox(bbox, w_img, h_img)
    if clipped is None:
        return None
    x, y, w, h = clipped
    dx, dy = int(w * (1 - core) / 2), int(h * (1 - core) / 2)
    roi = frame_bgr[y + dy: y + h - dy, x + dx: x + w - dx]
    if roi.size == 0:
        return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.int32)

    bright = hsv[:, 2] >= 70
    if bright.mean() >= 0.2:
        hsv = hsv[bright]
    hue = np.where((hsv[:, 1] < 50) | (hsv[:, 2] < 40), 0, hsv[:, 0])
    sat = np.where(hsv[:, 2] < 40, 0, hsv[:, 1])
    idx = ((hue * _SIG_BINS[0] // 180).clip(0, _SIG_BINS[0] - 1) * _SIG_BINS[1] * _SIG_BINS[2]
           + (sat * _SIG_BINS[1] // 256).clip(0, _SIG_BINS[1] - 1) * _SIG_BINS[2]
           + (hsv[:, 2] * _SIG_BINS[2] // 256).clip(0, _SIG_BINS[2] - 1))
    hist = np.bincount(idx, minlength=int(np.prod(_SIG_BINS))).astype(np.float64)
    return hist / hist.sum()


def signature_similarity(a, b) -> float:
    if a is None or b is None:
        return 0.0
    return float(np.minimum(a, b).sum())

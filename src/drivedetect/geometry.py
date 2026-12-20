from __future__ import annotations
from typing import Optional, Tuple
import numpy as np

BBox = Tuple[int, int, int, int] # kutuyu tanımlar

def bbox_center(bbox: BBox) -> Tuple[float, float]:
    x, y, w, h = bbox # kutu merkezini hesapla
    return x + w / 2.0, y + h / 2.0


def visible_fraction(bbox: BBox, width: int, height: int) -> float:
    x, y, w, h = bbox # kutu ıcınde gorunen alan hesabı
    if w <= 0 or h <= 0:
        return 0.0
    ix = max(0, min(x + w, width) - max(x, 0))
    iy = max(0, min(y + h, height) - max(y, 0))
    return (ix * iy) / float(w * h)

def clip_bbox(bbox: BBox, width: int, height: int) -> Optional[BBox]:
    x, y, w, h = bbox  
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(width, x + w), min(height, y + h)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None # kutu sınırına fore sıler kutuyu
    return int(x0), int(y0), int(x1 - x0), int(y1 - y0)

#  # (arastır ? matrix hesabı ıcın)

def to_3x3(matrix: np.ndarray) -> np.ndarray:
    m = np.asarray(matrix, dtype=np.float64)
    if m.shape == (3, 3):
        return m
    if m.shape != (2, 3):
        raise ValueError(f"expected a 2x3 or 3x3 matrix, got {m.shape}")
    return np.vstack([m, [0.0, 0.0, 1.0]])

def apply_transform(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    m = to_3x3(matrix)
    pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
    homog = np.hstack([pts, np.ones((len(pts), 1))])
    out = homog @ m.T
    out = out[:, :2] / out[:, 2:3]
    return out

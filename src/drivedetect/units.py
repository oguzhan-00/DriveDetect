"""ihanın irtifası, kamera açısı ve eğimi belirtilmelidir."""
from __future__ import annotations
import math

def ground_homography(width_px: int, height_px: int, hfov_deg: float, altitude_m: float,
                      pitch_deg: float = 0.0):

    import numpy as np
    # altitude_m = iha irtifası
    # altitude_m = egim
    # hfov_deg = yatay gorus acısı
    if altitude_m <= 0 or width_px <= 0 or height_px <= 0 or not 0 < hfov_deg < 180: # irtifa ve acılar pozitif ve belli sınırlarda olmalı
        raise ValueError("need altitude > 0, 0 < hfov < 180 degrees and a positive image size")
    if not 0 <= pitch_deg < 90:
        raise ValueError("pitch_deg is measured from straight down and must be in [0, 90)")
    f = (width_px / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    cx, cy = width_px / 2.0, height_px / 2.0
    # s, c,h = sin,cos,altitude
    s, c, h = math.sin(math.radians(pitch_deg)), math.cos(math.radians(pitch_deg)), altitude_m
    return np.array([ #matris dönüşümü
        [h / f, 0.0, -h * cx / f],
        [0.0, -h * c / f, h * (s + c * cy / f)],
        [0.0, s / f, c - s * cy / f],
    ])


def image_to_ground(matrix, points):
    import numpy as np

    pts = np.atleast_2d(np.asarray(points, dtype=float))
    homog = np.hstack([pts, np.ones((len(pts), 1))]) @ np.asarray(matrix).T
    out = np.full((len(pts), 2), np.nan)
    ok = homog[:, 2] > 1e-9
    out[ok] = homog[ok, :2] / homog[ok, 2:3]
    return out
from __future__ import annotations
from typing import Optional, Sequence, Tuple
import cv2
import numpy as np
from .geometry import BBox, apply_transform
from .tracking import TrackResult, TrackStatus
"""kırmızı,yeşil kutuları ve sol üst bilgi kutusunu çizdirdik"""
TARGET_COLOR = (0, 0, 255)  # kırmızı
OTHER_COLOR = (0, 200, 0)  # yeşil


def project_trail(ref_points: np.ndarray, frame_to_ref: np.ndarray) -> np.ndarray:
   # ilk konum son konum arası hesap
    pts = ref_points[~np.isnan(ref_points[:, 0])]
    if len(pts) == 0: # kayıp kareleri eledeik
        return pts.reshape(0, 2)
    return apply_transform(np.linalg.inv(frame_to_ref), pts)


def _draw_text(img: np.ndarray, text: str, org, color=(255, 255, 255), scale=0.5) -> None:
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw_overlay(
    frame: np.ndarray,
    result: TrackResult,
    label: str,
    trail_xy: Optional[np.ndarray] = None,
    hud_lines: Sequence[str] = (),
    others: Sequence[Tuple[BBox, str]] = (),
) -> np.ndarray:

    out = frame.copy()
    color = TARGET_COLOR

    for (ox, oy, ow, oh), name in others:  # yeşil kutular, arac renk tespit
        cv2.rectangle(out, (ox, oy), (ox + ow, oy + oh), OTHER_COLOR, 2, cv2.LINE_AA)
        _draw_text(out, name, (ox, max(14, oy - 6)), OTHER_COLOR) # renk adı kutunun 6 pixel üstüne 

    if trail_xy is not None and len(trail_xy) > 1: # takip cizgisi cizimi
        pts = np.round(trail_xy).astype(np.int32)
        n = len(pts)
        for i in range(1, n):
            fade = i / n  # takip çizgisinin soluklaşması
            seg_color = tuple(int(c * (0.3 + 0.7 * fade)) for c in (0, 255, 255)) #0.3 parlaklık sarı renk
            cv2.line(out, tuple(pts[i - 1]), tuple(pts[i]), seg_color, 1 + int(2 * fade), cv2.LINE_AA)

    if result.bbox is not None: # Hedef arac kutusunun kırmızıya cizme
        x, y, w, h = result.bbox
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2, cv2.LINE_AA)
        _draw_text(out, label, (x, max(14, y - 6)), color) # renk adı kutunun 6 pixel üstüne 
    else:
        _draw_text(out, "TARGET LOST - searching...", (12, out.shape[0] - 14), color, 0.6)

    if hud_lines:
        pad, line_h = 6, 18
        panel_h = pad * 2 + line_h * len(hud_lines)
        panel_w = 8 + max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] for t in hud_lines) + pad
        roi = out[0:panel_h, 0:panel_w]
        roi[:] = (roi * 0.45).astype(np.uint8)
        for i, line in enumerate(hud_lines):
            _draw_text(out, line, (8, pad + line_h * (i + 1) - 5))
    return out

"""
Kontrol mekanizması:
 1. aracın doku ve sekli benzer mi
 2. kutu ıcındeki aracın uzaklıgı son tespit edilene yakın mı
 3. arac rengi benzer mi
"""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Tuple
import cv2
import numpy as np
from .color import color_signature, signature_similarity
from .geometry import BBox, bbox_center, clip_bbox, visible_fraction

class TrackStatus(str, Enum):
    TRACKING = "tracking"
    REACQUIRED = "reacquired"
    LOST = "lost"

@dataclass(frozen=True)
class TrackResult:
    status: TrackStatus
    bbox: Optional[BBox]
    score: float  # [-1, 1] bu aralıkta benzerdi. 0.0 ise kayıptır.

    @property
    def is_tracking(self) -> bool:
        return self.status is not TrackStatus.LOST

def create_csrt():
    """Create a CSRT tracker across OpenCV builds"""
    if hasattr(cv2, "TrackerCSRT_create"):
        return cv2.TrackerCSRT_create()
    if hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerCSRT_create"):
        return cv2.legacy.TrackerCSRT_create()
    raise RuntimeError(
        "CSRT tracker not available. Install opencv-contrib-python"
    )

class TargetTracker:
    def __init__(
        self,
        lost_threshold: float = 0.30, # doku benzerliği esigi
        lost_patience: int = 3, # yanyana 3 kare kaybolursa
        reacquire_threshold: float = 0.60, # geri arama esigi
        template_refresh: int = 5,
        refresh_score: float = 0.5,
        min_visible: float = 0.5,
        color_threshold: float = 0.40,
        color_patience: int = 2, # renk 2 kare aynı değilse
    ) -> None:
        self.lost_threshold = lost_threshold
        self.lost_patience = lost_patience
        self.reacquire_threshold = reacquire_threshold
        self.template_refresh = template_refresh
        self.refresh_score = refresh_score
        self.min_visible = min_visible
        self.color_threshold = color_threshold
        self.color_patience = color_patience
        self._tracker = None
        self._templates: List[np.ndarray] = []
        self._signatures: list = []
        self._size: Tuple[int, int] = (0, 0)
        self._last_bbox: Optional[BBox] = None
        self._low_score_run = 0
        self._low_color_run = 0
        self._lost_frames = 0
        self._since_refresh = 0
        self._retract = 0
        self.rejections = {"appearance": 0, "color": 0, "jump": 0, "candidate_color": 0}

    @property
    def last_bbox(self) -> Optional[BBox]:
        return self._last_bbox

    @property
    def size(self) -> Tuple[int, int]:
        """Hedef kutu boyutu"""
        return self._size

    def init(self, frame: np.ndarray, bbox: BBox) -> None:
        h, w = frame.shape[:2]
        clipped = clip_bbox(tuple(int(v) for v in bbox), w, h) # ilk kutu boyutuna göre kırpma
        if clipped is None:
            raise ValueError(f"bbox {bbox} lies outside the {w}x{h} frame")
        self._size = (clipped[2], clipped[3])
        self._templates = [self._crop(frame, clipped), self._crop(frame, clipped)]
        sig = color_signature(frame, clipped)
        self._signatures = [sig, sig]
        self._start_csrt(frame, clipped)
        self._last_bbox = clipped
        self._low_score_run = self._low_color_run = self._lost_frames = self._since_refresh = 0
 # search_hint = beklenen ma_dev= max sapma 
    def update(self, frame: np.ndarray, search_hint: Optional[Tuple[float, float]] = None,
               max_dev: Optional[float] = None) -> TrackResult:
        """mevcut kutunun gidebilecegi max uzaklık"""
        if not self._templates:
            raise RuntimeError("TargetTracker.update() called before init()")
        h, w = frame.shape[:2]

        if self._tracker is not None:
            result = self._update_tracking(frame, w, h, search_hint, max_dev)
            if result is not None:
                return result
            self._tracker = None
        return self._try_reacquire(frame, search_hint)

    def reinit_at(self, frame: np.ndarray, bbox: BBox) -> None:
        #yeniden takip etmek
        h, w = frame.shape[:2]
        clipped = clip_bbox(tuple(int(v) for v in bbox), w, h)
        if clipped is None:
            raise ValueError(f"bbox {bbox} lies outside the {w}x{h} frame")
        self._start_csrt(frame, clipped)
        self._last_bbox = clipped
        self._low_score_run = self._low_color_run = self._lost_frames = 0

    def pop_retraction(self) -> int:
        n, self._retract = self._retract, 0
        return n

    def _update_tracking(self, frame, w, h, hint, max_dev) -> Optional[TrackResult]:
        ok, raw = self._tracker.update(frame)
        if not ok:
            return None
        bbox = tuple(int(round(v)) for v in raw)
        if visible_fraction(bbox, w, h) < self.min_visible:
            return None # karede arac tam gozukmuyorsa iptal 
        clipped = clip_bbox(bbox, w, h)
        if clipped is None:
            return None
        if hint is not None and max_dev is not None:
            cx, cy = bbox_center(clipped)
            if np.hypot(cx - hint[0], cy - hint[1]) > max_dev:
                self.rejections["jump"] += 1
                return None

        score = self._score(frame, clipped)
        csim = self.color_similarity(frame, clipped)
        self._low_score_run = self._low_score_run + 1 if score < self.lost_threshold else 0
        self._low_color_run = self._low_color_run + 1 if csim < self.color_threshold else 0
        if self._low_color_run >= self.color_patience:
            self.rejections["color"] += 1
            self._retract = self.color_patience - 1  
            return None
        if self._low_score_run >= self.lost_patience:
            self.rejections["appearance"] += 1
            return None
        self._last_bbox = clipped
        self._lost_frames = 0
        self._maybe_refresh(frame, clipped, score, csim)
        return TrackResult(TrackStatus.TRACKING, clipped, score)

    def _start_csrt(self, frame: np.ndarray, bbox: BBox) -> None:
        self._tracker = create_csrt()
        self._tracker.init(frame, bbox)

    def _crop(self, img: np.ndarray, bbox: BBox) -> np.ndarray:
        x, y, bw, bh = bbox
        patch = img[y: y + bh, x: x + bw]
        return cv2.resize(patch, self._size, interpolation=cv2.INTER_AREA)

    def _score(self, img: np.ndarray, bbox: BBox) -> float:
        patch = self._crop(img, bbox)
        best = -1.0
        for tpl in self._templates:
            val = float(cv2.matchTemplate(patch, tpl, cv2.TM_CCOEFF_NORMED)[0, 0])
            if np.isfinite(val):
                best = max(best, val)
        return best

    def color_similarity(self, img: np.ndarray, bbox: BBox) -> float:
        sig = color_signature(img, bbox)
        return max(signature_similarity(sig, ref) for ref in self._signatures)

    def _maybe_refresh(self, img: np.ndarray, bbox: BBox, score: float, csim: float) -> None:
        self._since_refresh += 1
        if self._since_refresh >= self.template_refresh and score > self.refresh_score \
                and csim > self.color_threshold + 0.1:
            self._templates[1] = self._crop(img, bbox)
            self._signatures[1] = color_signature(img, bbox)
            self._since_refresh = 0

    @staticmethod
    def _peaks(res: np.ndarray, count: int, tw: int, th: int):
        res = res.copy()
        for _ in range(count):
            _, val, _, loc = cv2.minMaxLoc(res)
            yield float(val), loc
            x0, y0 = max(0, loc[0] - tw // 2), max(0, loc[1] - th // 2)
            res[y0: loc[1] + th // 2 + 1, x0: loc[0] + tw // 2 + 1] = -1.0

    def _try_reacquire(self, frame: np.ndarray, hint) -> TrackResult:
        self._lost_frames += 1
        h, w = frame.shape[:2]
        if hint is None and self._last_bbox is not None:
            hint = bbox_center(self._last_bbox)
        tw, th = self._size
        if hint is not None and tw < w and th < h:
            radius = max(tw, th) * (2.0 + 0.25 * self._lost_frames)
            x0 = int(max(0, hint[0] - radius)); x1 = int(min(w, hint[0] + radius))
            y0 = int(max(0, hint[1] - radius)); y1 = int(min(h, hint[1] + radius))
            window = frame[y0:y1, x0:x1]
            if window.shape[0] >= th and window.shape[1] >= tw:
                candidates = []
                for tpl in self._templates:
                    res = cv2.matchTemplate(window, tpl, cv2.TM_CCOEFF_NORMED)
                    candidates.extend(self._peaks(res, 3, tw, th))
                for val, loc in sorted(candidates, key=lambda c: -c[0]):
                    if val < self.reacquire_threshold:
                        break
                    bbox = (x0 + loc[0], y0 + loc[1], tw, th)
                    # seklı benzer ama rengi farklı olanlar
                    if self.color_similarity(frame, bbox) < self.color_threshold:
                        self.rejections["candidate_color"] += 1
                        continue
                    self._start_csrt(frame, bbox)
                    self._last_bbox = bbox
                    self._low_score_run = self._low_color_run = 0
                    self._lost_frames = 0
                    return TrackResult(TrackStatus.REACQUIRED, bbox, val)
        return TrackResult(TrackStatus.LOST, None, 0.0)

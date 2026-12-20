from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import cv2
import numpy as np
from .geometry import BBox, apply_transform, to_3x3
"""

Kamera hareketine göre 


"""

@dataclass(frozen=True)
class GlobalMotion:
    dx: float
    dy: float
    rotation_deg: float
    scale: float

@dataclass(frozen=True)
class MotionEstimate:
    frame_to_prev: np.ndarray  # son kare -> önceki kare
    frame_to_ref: np.ndarray  # son kare -> ilk kare
    n_matches: int
    n_inliers: int
    valid: bool  
    
    @property
    def inlier_ratio(self) -> float:
        return self.n_inliers / self.n_matches if self.n_matches else 0.0


def global_motion(frame_to_prev: np.ndarray, frame_size: tuple) -> GlobalMotion:

    prev_to_cur = np.linalg.inv(to_3x3(frame_to_prev))
    centre = np.array([[frame_size[0] / 2.0, frame_size[1] / 2.0]])
    moved = apply_transform(prev_to_cur, centre)[0]
    rotation = float(np.degrees(np.arctan2(prev_to_cur[1, 0], prev_to_cur[0, 0])))
    scale = float(np.hypot(prev_to_cur[0, 0], prev_to_cur[1, 0]))
    return GlobalMotion(
        dx=float(moved[0] - centre[0, 0]),
        dy=float(moved[1] - centre[0, 1]),
        rotation_deg=rotation,
        scale=scale,
    )

def _plausible(h_mat: np.ndarray, shape: tuple) -> bool:
    if not np.all(np.isfinite(h_mat)) or abs(h_mat[2, 2]) < 1e-12:
        return False
    h, w = shape[:2]
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64)
    moved = apply_transform(h_mat / h_mat[2, 2], corners)
    if not np.all(np.isfinite(moved)) or np.abs(moved - corners).max() > 0.25 * np.hypot(w, h):
        return False
    area = cv2.contourArea(moved.astype(np.float32))
    return 0.7 * w * h < area < 1.3 * w * h and cv2.isContourConvex(moved.astype(np.float32).reshape(-1, 1, 2))


class CameraMotionEstimator:

    def __init__(
        self,
        n_features: int = 1500,
        ransac_threshold: float = 3.0,
        min_inliers: int = 12,
        exclude_margin: float = 0.3,
        motion_model: str = "similarity",
    ) -> None:
        if motion_model not in ("similarity", "homography"):
            raise ValueError("motion_model must be 'similarity' or 'homography'")
        self._model = motion_model
        self._orb = cv2.ORB_create(nfeatures=n_features, fastThreshold=10)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self._ransac_threshold = ransac_threshold
        self._min_inliers = min_inliers
        self._margin = exclude_margin
        self.reset()

    def reset(self) -> None:
        self._prev_kp: Optional[tuple] = None
        self._prev_desc: Optional[np.ndarray] = None
        self._frame_to_ref = np.eye(3)

    def _mask(self, shape: tuple, exclude: Optional[BBox]) -> Optional[np.ndarray]:
        if exclude is None:
            return None
        h, w = shape[:2]
        x, y, bw, bh = exclude
        mx, my = int(bw * self._margin), int(bh * self._margin)
        mask = np.full((h, w), 255, dtype=np.uint8)
        mask[max(0, y - my): max(0, y + bh + my), max(0, x - mx): max(0, x + bw + mx)] = 0
        return mask

    def update(self, gray: np.ndarray, exclude: Optional[BBox] = None) -> MotionEstimate:
        kp, desc = self._orb.detectAndCompute(gray, self._mask(gray.shape, exclude))
        identity = np.eye(3)

        if self._prev_desc is None:
            self._prev_kp, self._prev_desc = kp, desc
            return MotionEstimate(identity, self._frame_to_ref.copy(), 0, 0, True)

        frame_to_prev, n_matches, n_inliers, valid = identity, 0, 0, False
        if desc is not None and self._prev_desc is not None and len(kp) >= 4:
            matches = self._matcher.match(desc, self._prev_desc)
            n_matches = len(matches)
            if n_matches >= self._min_inliers:
                src = np.float32([kp[m.queryIdx].pt for m in matches])
                dst = np.float32([self._prev_kp[m.trainIdx].pt for m in matches])
                if self._model == "homography":
                    h_mat, h_in = cv2.findHomography(src, dst, cv2.RANSAC, self._ransac_threshold,
                                                     maxIters=2000, confidence=0.99)
                    if h_mat is not None and h_in is not None and int(h_in.sum()) >= self._min_inliers \
                            and _plausible(h_mat, gray.shape):
                        frame_to_prev, valid, n_inliers = h_mat / h_mat[2, 2], True, int(h_in.sum())
                if not valid:
                    affine, inliers = cv2.estimateAffinePartial2D(
                        src, dst, method=cv2.RANSAC,
                        ransacReprojThreshold=self._ransac_threshold,
                        maxIters=2000, confidence=0.99,
                    )
                    if affine is not None and inliers is not None:
                        n_inliers = int(inliers.sum())
                        if n_inliers >= self._min_inliers:
                            frame_to_prev, valid = to_3x3(affine), True

        self._frame_to_ref = self._frame_to_ref @ frame_to_prev
        self._prev_kp, self._prev_desc = kp, desc
        return MotionEstimate(frame_to_prev, self._frame_to_ref.copy(), n_matches, n_inliers, valid)

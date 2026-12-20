from __future__ import annotations
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np


class Trajectory:

    def __init__(self, fps: float) -> None:
        if fps <= 0:
            raise ValueError("fps must be positive")
        self.fps = float(fps)
        self._frames: List[int] = []
        self._img: List[Tuple[float, float]] = []
        self._ref: List[Tuple[float, float]] = []

    def add(self, frame_idx: int, img_xy: Optional[Tuple[float, float]],
            ref_xy: Optional[Tuple[float, float]]) -> None:
        nan = (float("nan"), float("nan"))
        self._frames.append(int(frame_idx))
        self._img.append(img_xy if img_xy is not None else nan)
        self._ref.append(ref_xy if ref_xy is not None else nan)

    def invalidate_last(self, n: int) -> None:
        """Mark the last ``n`` samples as untracked (they were later found to be on the wrong object)."""
        nan = (float("nan"), float("nan"))
        for i in range(max(0, len(self._frames) - n), len(self._frames)):
            self._img[i] = nan
            self._ref[i] = nan

    def __len__(self) -> int:
        return len(self._frames)

    @property
    def frames(self) -> np.ndarray:
        return np.asarray(self._frames, dtype=int)

    @property
    def times(self) -> np.ndarray:
        return self.frames / self.fps

    @property
    def img_xy(self) -> np.ndarray:
        return np.asarray(self._img, dtype=float).reshape(-1, 2)

    @property
    def ref_xy(self) -> np.ndarray:
        return np.asarray(self._ref, dtype=float).reshape(-1, 2)

    @property
    def tracked(self) -> np.ndarray:
        return ~np.isnan(self.ref_xy[:, 0])


def moving_average(points: np.ndarray, window: int) -> np.ndarray:

    n = len(points)
    window = int(window)
    if window <= 1 or n < 3:
        return points.copy()
    half = min(window // 2, (n - 1) // 2)
    csum = np.vstack([np.zeros((1, points.shape[1])), np.cumsum(points, axis=0)])
    idx = np.arange(n)
    h = np.minimum(half, np.minimum(idx, n - 1 - idx))  # per-sample half-width
    lo, hi = idx - h, idx + h + 1
    return (csum[hi] - csum[lo]) / (2 * h + 1)[:, None]


def tracked_segments(traj: Trajectory) -> List[np.ndarray]:

    idx = np.flatnonzero(traj.tracked)
    if len(idx) == 0:
        return []
    return np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)


def speed_profile(traj: Trajectory, smooth_window: int = 5) -> np.ndarray:
    out = np.full(len(traj), np.nan)
    for seg in tracked_segments(traj):
        if len(seg) < 2:
            continue
        pos = moving_average(traj.ref_xy[seg], smooth_window)
        vel = np.gradient(pos, traj.times[seg], axis=0)
        out[seg] = np.hypot(vel[:, 0], vel[:, 1])
    return out

def recent_speed(times: np.ndarray, ref_xy: np.ndarray, window: int = 6) -> Optional[float]:
    ok = ~np.isnan(ref_xy[:, 0])
    t, p = times[ok][-window:], ref_xy[ok][-window:]
    if len(t) < 2 or t[-1] <= t[0]:
        return None
    return float(np.hypot(*(p[-1] - p[0])) / (t[-1] - t[0]))


def _path_length(points: np.ndarray) -> float:
    if len(points) < 2:
        return 0.0
    d = np.diff(points, axis=0)
    return float(np.hypot(d[:, 0], d[:, 1]).sum())

@dataclass
class MotionStats:
    frames_total: int
    frames_tracked: int
    tracking_ratio: float
    tracking_gaps: int
    duration_s: float
    path_length_px: float
    displacement_px: float
    straightness: float   
    mean_speed_px_s: float
    median_speed_px_s: float
    p95_speed_px_s: float
    max_speed_px_s: float
    stopped_ratio: float
    net_heading_deg: float   
    total_turning_deg: float
    uncompensated_path_length_px: float   
    camera_induced_error_pct: float

    def to_dict(self) -> Dict[str, float]:
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in asdict(self).items()}

def compute_stats(traj: Trajectory, smooth_window: int = 5, stop_speed_px_s: float = 5.0) -> MotionStats:
    segs = tracked_segments(traj)
    n_total = len(traj)
    n_tracked = sum(len(sg) for sg in segs)
    base = dict(
        frames_total=n_total, frames_tracked=n_tracked,
        tracking_ratio=n_tracked / n_total if n_total else 0.0,
        tracking_gaps=max(0, len(segs) - 1),
        duration_s=float(traj.times[segs[-1][-1]] - traj.times[segs[0][0]]) if n_tracked > 1 else 0.0,
    )
    usable = [sg for sg in segs if len(sg) >= 2]
    if not usable:
        return MotionStats(**base, path_length_px=0.0, displacement_px=0.0, straightness=0.0,
                           mean_speed_px_s=0.0, median_speed_px_s=0.0, p95_speed_px_s=0.0,
                           max_speed_px_s=0.0, stopped_ratio=0.0, net_heading_deg=0.0,
                           total_turning_deg=0.0, uncompensated_path_length_px=0.0,
                           camera_induced_error_pct=0.0)

    path = naive = turning = 0.0
    speeds, moving_flags = [], []
    first_pos = last_pos = None
    for sg in usable:
        pos = moving_average(traj.ref_xy[sg], smooth_window)
        vel = np.gradient(pos, traj.times[sg], axis=0)
        sp = np.hypot(vel[:, 0], vel[:, 1])
        mv = sp > stop_speed_px_s
        path += _path_length(pos)
        naive += _path_length(moving_average(traj.img_xy[sg], smooth_window))
        if mv.sum() >= 2:
            heading = np.unwrap(np.arctan2(vel[mv, 1], vel[mv, 0]))
            turning += float(np.degrees(np.abs(np.diff(heading)).sum()))
        speeds.append(sp)
        moving_flags.append(mv)
        first_pos = pos[0] if first_pos is None else first_pos
        last_pos = pos[-1]
    speed = np.concatenate(speeds)
    moving = np.concatenate(moving_flags)
    d = last_pos - first_pos
    disp = float(np.hypot(*d))

    return MotionStats(
        **base,
        path_length_px=path,
        displacement_px=disp,
        straightness=min(1.0, disp / path) if path > 0 else 0.0,
        mean_speed_px_s=float(speed.mean()),
        median_speed_px_s=float(np.median(speed)),
        p95_speed_px_s=float(np.percentile(speed, 95)),
        max_speed_px_s=float(speed.max()),
        stopped_ratio=float(1.0 - moving.mean()),
        net_heading_deg=float(np.degrees(np.arctan2(d[1], d[0]))) if disp > 0 else 0.0,
        total_turning_deg=turning,
        uncompensated_path_length_px=naive,
        camera_induced_error_pct=float((naive - path) / path * 100.0) if path > 0 else 0.0,
    )

@dataclass
class Heatmap:
    values: np.ndarray  
    x_min: float
    y_min: float
    bin_px: float

    @property
    def extent(self) -> Tuple[float, float, float, float]:
        h, w = self.values.shape
        return (self.x_min, self.x_min + w * self.bin_px, self.y_min + h * self.bin_px, self.y_min)

    def peak_xy(self) -> Tuple[float, float]:
        r, c = np.unravel_index(np.argmax(self.values), self.values.shape)
        return (self.x_min + (c + 0.5) * self.bin_px, self.y_min + (r + 0.5) * self.bin_px)

    def to_color_image(self) -> np.ndarray:
        peak = self.values.max()
        norm = (self.values / peak * 255).astype(np.uint8) if peak > 0 else np.zeros(self.values.shape, np.uint8)
        return cv2.applyColorMap(norm, cv2.COLORMAP_JET)

def build_heatmap(ref_xy: np.ndarray, sigma_px: float = 12.0, bin_px: float = 4.0,
                  padding_px: float = 40.0) -> Optional[Heatmap]:
    pts = ref_xy[~np.isnan(ref_xy[:, 0])]
    if len(pts) == 0:
        return None
    x_min, y_min = pts.min(axis=0) - padding_px
    x_max, y_max = pts.max(axis=0) + padding_px
    w = int(np.ceil((x_max - x_min) / bin_px)) + 1
    h = int(np.ceil((y_max - y_min) / bin_px)) + 1
    grid = np.zeros((h, w), dtype=np.float32)
    cols = ((pts[:, 0] - x_min) / bin_px).astype(int)
    rows = ((pts[:, 1] - y_min) / bin_px).astype(int)
    np.add.at(grid, (rows, cols), 1.0)
    k = max(1.0, sigma_px / bin_px)
    grid = cv2.GaussianBlur(grid, (0, 0), sigmaX=k, sigmaY=k)
    return Heatmap(grid, float(x_min), float(y_min), float(bin_px))

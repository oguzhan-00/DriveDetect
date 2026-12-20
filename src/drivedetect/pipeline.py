from __future__ import annotations
import json
import time
from collections import Counter, deque
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Tuple
import cv2
import numpy as np
from .analytics import (Heatmap, MotionStats, Trajectory, build_heatmap, compute_stats, recent_speed, speed_profile)
from .color import dominant_color
from .geometry import BBox, apply_transform, bbox_center
from .stabilization import CameraMotionEstimator, GlobalMotion, MotionEstimate, global_motion
from .units import ground_homography, image_to_ground
from .tracking import TargetTracker, TrackResult, TrackStatus
from .video import VideoMeta, VideoWriter, probe, read_frames
from .visualization import draw_overlay, project_trail
from .detection import Detection, pick_candidate

@dataclass
class PipelineConfig:
    stabilize: bool = True   
    orb_features: int = 1500
    ransac_threshold: float = 3.0
    min_inliers: int = 12
    lost_threshold: float = 0.30
    lost_patience: int = 3
    reacquire_threshold: float = 0.60
    color_threshold: float = 0.40   
    jump_min_px: float = 20.0   
    jump_factor: float = 4.0   
    smooth_window: int = 5
    stop_speed_px_s: float = 5.0
    trail_length: int = 60
    heatmap_sigma_px: float = 12.0
    label: str = "T1"
    meters_per_pixel: Optional[float] = None   
    motion_model: str = "similarity"  
    altitude_m: Optional[float] = None   
    hfov_deg: Optional[float] = None
    pitch_deg: float = 0.0   
    stop_speed_m_s: float = 0.5
    detect_every: int = 3   
    detect_min_similarity: float = 0.50   
    detect_min_margin: float = 0.08   
    overlay_detect_every: int = 1  
    overlay_min_conf: float = 0.25   
    overlay_min_conf_large: float = 0.45  

    def __post_init__(self) -> None:
        if self.meters_per_pixel is not None and not self.meters_per_pixel > 0:
            raise ValueError("meters_per_pixel must be positive")
        if self.motion_model not in ("similarity", "homography"):
            raise ValueError("motion_model must be 'similarity' or 'homography'")
        if (self.altitude_m is None) != (self.hfov_deg is None):
            raise ValueError("altitude_m and hfov_deg must be given together")
        if self.altitude_m is not None and self.meters_per_pixel is not None:
            raise ValueError("use either meters_per_pixel or altitude_m + hfov_deg, not both")

    @classmethod
    def from_dict(cls, data: dict) -> "PipelineConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**data)

    @classmethod
    def from_json(cls, path) -> "PipelineConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_dict(self) -> dict:
        return asdict(self)

@dataclass
class FrameRecord:
    frame: int
    status: str
    bbox: Optional[BBox]
    img_xy: Optional[Tuple[float, float]]
    ref_xy: Optional[Tuple[float, float]]
    score: float
    motion: GlobalMotion
    inlier_ratio: float
    motion_valid: bool

@dataclass
class PipelineResult:
    meta: VideoMeta
    records: List[FrameRecord]
    trajectory: Trajectory
    stats: MotionStats
    speeds: np.ndarray
    heatmap: Optional[Heatmap]
    color: str
    processing_fps: float
    output_video: Optional[str] = None
    config: PipelineConfig = field(default_factory=PipelineConfig)
    rejections: Dict[str, int] = field(default_factory=dict) 
    ground_trajectory: Optional[Trajectory] = None   
    metric_stats: Optional[MotionStats] = None  
    metric_speeds: Optional[np.ndarray] = None  
    metric_source: str = ""
    detector_reacquisitions: int = 0

    @property
    def reacquisitions(self) -> int:
        return sum(1 for r in self.records if r.status == TrackStatus.REACQUIRED.value)


def _same_object(a: BBox, b: BBox) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = iw * ih
    if inter / float(aw * ah + bw * bh - inter + 1e-9) > 0.3:
        return True
    (acx, acy), (bcx, bcy) = bbox_center(a), bbox_center(b)
    return (bx <= acx <= bx + bw and by <= acy <= by + bh) or (ax <= bcx <= ax + aw and ay <= bcy <= ay + ah)


class GroundMapper:
    def __init__(self, scale: Optional[float] = None, matrix: Optional[np.ndarray] = None, description: str = "") -> None:
        self.scale, self.matrix, self.description = scale, matrix, description

    @classmethod
    def from_config(cls, cfg: "PipelineConfig", meta: VideoMeta) -> Optional["GroundMapper"]:
        if cfg.altitude_m is not None:
            m = ground_homography(meta.width, meta.height, cfg.hfov_deg, cfg.altitude_m, cfg.pitch_deg)
            return cls(matrix=m, description=(f"ground homography: altitude {cfg.altitude_m} m, hfov {cfg.hfov_deg} deg, "
                                              f"pitch {cfg.pitch_deg} deg from nadir"))
        if cfg.meters_per_pixel is not None:
            return cls(scale=cfg.meters_per_pixel, description=f"scalar scale {cfg.meters_per_pixel} m/px (nadir)")
        return None

    def map(self, xy) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(xy, dtype=float))
        return pts * self.scale if self.matrix is None else image_to_ground(self.matrix, pts)


class _MotionPredictor:
    def __init__(self, window: int = 8) -> None:
        self._hist: deque = deque(maxlen=window)

    def add(self, idx: int, ref_xy) -> None:
        self._hist.append((idx, np.asarray(ref_xy, dtype=float)))

    def drop_last(self, n: int) -> None:
        for _ in range(min(n, len(self._hist))):
            self._hist.pop()

    def predict(self, idx: int):
        if not self._hist:
            return None
        last_idx, last = self._hist[-1]
        first_idx, first = self._hist[0]
        vel = (last - first) / (last_idx - first_idx) if last_idx > first_idx else np.zeros(2)
        return last + vel * (idx - last_idx), float(np.hypot(*vel))


def run_frames(
    frames: Iterable[Tuple[int, np.ndarray]],
    meta: VideoMeta,
    bbox: BBox,
    config: Optional[PipelineConfig] = None,
    output_video: Optional[str] = None,
    on_frame: Optional[Callable[[int], None]] = None,
    on_display: Optional[Callable[[np.ndarray], bool]] = None,
    detector=None,
) -> PipelineResult:
    cfg = config or PipelineConfig()
    estimator = CameraMotionEstimator(cfg.orb_features, cfg.ransac_threshold, cfg.min_inliers,
                                      motion_model=cfg.motion_model)
    mapper = GroundMapper.from_config(cfg, meta)
    ground_traj = Trajectory(meta.fps) if mapper is not None else None
    ground_hist = np.full((0, 2), np.nan)
    first = True
    lost_run = 0
    det_cache: Dict[int, List[Detection]] = {}
    others: List[Tuple[BBox, str]] = []

    def get_dets(i, fr):
        if i not in det_cache:
            det_cache.clear()
            det_cache[i] = detector.detect(fr)
        return det_cache[i]

    detector_reacq = 0
    tracker = TargetTracker(cfg.lost_threshold, cfg.lost_patience, cfg.reacquire_threshold,
                            color_threshold=cfg.color_threshold)
    predictor = _MotionPredictor()
    prev_tracking = True
    traj = Trajectory(meta.fps)
    records: List[FrameRecord] = []
    colors: Counter = Counter()
    writer = VideoWriter(output_video, meta.fps, (meta.width, meta.height)) if output_video else None
    size = (meta.width, meta.height)
    started = time.perf_counter()
    n = 0

    try:
        for idx, frame in frames:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            exclude = bbox if first else (tracker.last_bbox if prev_tracking else None)
            est = estimator.update(gray, exclude=exclude)
            frame_to_ref = est.frame_to_ref if cfg.stabilize else np.eye(3)

            if first:
                tracker.init(frame, bbox)
                result = TrackResult(TrackStatus.TRACKING, tracker.last_bbox, 1.0)
            else:
                hint = max_dev = None
                pred = predictor.predict(idx)
                if pred is not None:
                    pred_ref, step = pred
                    hint = tuple(apply_transform(np.linalg.inv(frame_to_ref), pred_ref)[0])
                    # a box may not jump further than a car length / a few steps from where it should be
                    max_dev = max(cfg.jump_min_px, float(max(tracker.size)), cfg.jump_factor * step)
                result = tracker.update(frame, hint, max_dev)
                lost_run = lost_run + 1 if result.bbox is None else 0
                if result.bbox is None and detector is not None and lost_run % max(1, cfg.detect_every) == 1 % max(1, cfg.detect_every):
                    radius = max(tracker.size) * (6.0 + 0.5 * lost_run) if hint is not None else None
                    pick = pick_candidate(frame, get_dets(idx, frame), tracker.color_similarity,
                                          cfg.detect_min_similarity, cfg.detect_min_margin, hint, radius)
                    if pick is not None:
                        tracker.reinit_at(frame, pick.bbox)
                        result = TrackResult(TrackStatus.REACQUIRED, tracker.last_bbox, pick.confidence)
                        detector_reacq += 1
                        lost_run = 0
            retract = tracker.pop_retraction() if not first else 0
            if retract:  
                for rec in records[-retract:]:
                    rec.status, rec.bbox, rec.img_xy, rec.ref_xy = "rejected", None, None, None
                traj.invalidate_last(retract)
                if ground_traj is not None:
                    ground_traj.invalidate_last(retract)
                predictor.drop_last(retract)
            prev_tracking = result.bbox is not None

            img_xy = ref_xy = None
            if result.bbox is not None:
                img_xy = bbox_center(result.bbox)
                ref_xy = tuple(apply_transform(frame_to_ref, np.array(img_xy))[0])
                predictor.add(idx, ref_xy)
                colors[dominant_color(frame, result.bbox)] += 1
            traj.add(idx, img_xy, ref_xy)
            ground_now = None
            if ground_traj is not None:
                g_img = tuple(mapper.map(img_xy)[0]) if img_xy is not None else None
                g_ref = tuple(mapper.map(ref_xy)[0]) if ref_xy is not None else None
                if g_ref is not None and np.isnan(g_ref[0]):  
                    g_img = g_ref = None
                ground_traj.add(idx, g_img, g_ref)
                ground_now = g_ref
            records.append(FrameRecord(
                idx, result.status.value, result.bbox, img_xy, ref_xy, result.score,
                global_motion(est.frame_to_prev, size), est.inlier_ratio, est.valid,
            ))

            if writer is not None or on_display is not None:
                color_name = colors.most_common(1)[0][0] if colors else "unknown"
                speed = (recent_speed(ground_traj.times, ground_traj.ref_xy) if ground_traj is not None
                         else recent_speed(traj.times, traj.ref_xy))
                gm = records[-1].motion
                hud = [
                    f"frame {idx}  t={idx / meta.fps:.2f}s  [{result.status.value}]",
                    (f"speed {speed * 3.6:.1f} km/h" if ground_traj is not None
                     else f"speed {speed:.1f} px/s (ref plane)") if speed is not None else "speed n/a",
                    f"cam shift dx={gm.dx:+.1f} dy={gm.dy:+.1f} rot={gm.rotation_deg:+.2f}deg",
                    f"inliers {est.inlier_ratio:.0%}" + ("" if est.valid else " (fallback)"),
                ]
                trail = project_trail(traj.ref_xy[-cfg.trail_length:], frame_to_ref)
                label = f"{cfg.label} {color_name}"
                if speed is not None:
                    label += f" {speed * 3.6:.0f}km/h" if ground_traj is not None else f" {speed:.0f}px/s"
                if detector is not None and idx % max(1, cfg.overlay_detect_every) == 0:
                    others = []
                    for d in get_dets(idx, frame):
                        need = cfg.overlay_min_conf_large if d.label in ("bus", "truck") else cfg.overlay_min_conf
                        if d.confidence < need:
                            continue
                        if result.bbox is not None and _same_object(d.bbox, result.bbox):
                            continue   
                        others.append((d.bbox, dominant_color(frame, d.bbox)))
                annotated = draw_overlay(frame, result, label, trail, hud, others)
                if writer is not None:
                    writer.write(annotated)
                if on_display is not None and on_display(annotated):
                    n += 1
                    break
            n += 1
            first = False
            if on_frame:
                on_frame(idx)
    finally:
        if writer is not None:
            writer.close()

    elapsed = max(time.perf_counter() - started, 1e-9)
    stats = compute_stats(traj, cfg.smooth_window, cfg.stop_speed_px_s)
    return PipelineResult(
        meta=meta, records=records, trajectory=traj, stats=stats,
        speeds=speed_profile(traj, cfg.smooth_window),
        heatmap=build_heatmap(traj.ref_xy, cfg.heatmap_sigma_px),
        color=colors.most_common(1)[0][0] if colors else "unknown",
        processing_fps=n / elapsed, output_video=output_video, config=cfg,
        rejections=dict(tracker.rejections),
        ground_trajectory=ground_traj,
        metric_stats=(compute_stats(ground_traj, cfg.smooth_window, cfg.stop_speed_m_s) if ground_traj is not None else None),
        metric_speeds=(speed_profile(ground_traj, cfg.smooth_window) if ground_traj is not None else None),
        metric_source=mapper.description if mapper is not None else "",
        detector_reacquisitions=detector_reacq,
    )

def run_pipeline(
    video_path,
    bbox: BBox,
    config: Optional[PipelineConfig] = None,
    output_video: Optional[str] = None,
    max_frames: Optional[int] = None,
    on_frame: Optional[Callable[[int], None]] = None,
    on_display: Optional[Callable[[np.ndarray], bool]] = None,
    detector=None,
    start_frame: int = 0,
) -> PipelineResult:
    meta = probe(video_path)
    return run_frames(read_frames(video_path, max_frames, start_frame), meta, bbox, config, output_video, on_frame,
                      on_display, detector)

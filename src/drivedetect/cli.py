from __future__ import annotations
import argparse
import dataclasses
import sys
from pathlib import Path
from typing import List, Optional, Sequence
from . import __version__
from .pipeline import PipelineConfig, run_pipeline
from .reporting import save_outputs
from .detection import TargetGallery, YoloDetector, find_target
from .video import read_frames


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv", ".webm"}


class TargetNotFound(RuntimeError):
    """The target from target/ could not be found in the video."""

def apply_scale(cfg: PipelineConfig, args) -> PipelineConfig:
    """Fold --mpp / --altitude-m / --hfov-deg / --pitch-deg / --motion-model into the config."""
    if args.mpp is not None:
        if args.altitude_m is not None or args.hfov_deg is not None:
            raise ValueError("use either --mpp or --altitude-m with --hfov-deg, not both")
        if args.mpp <= 0:
            raise ValueError("--mpp must be positive")
        if args.pitch_deg:
            raise ValueError("--pitch-deg needs --altitude-m and --hfov-deg (a single --mpp assumes a nadir camera)")
        cfg = dataclasses.replace(cfg, meters_per_pixel=args.mpp)
    elif (args.altitude_m is None) != (args.hfov_deg is None):
        raise ValueError("--altitude-m and --hfov-deg must be given together")
    elif args.altitude_m is not None:
        cfg = dataclasses.replace(cfg, meters_per_pixel=None, altitude_m=args.altitude_m, hfov_deg=args.hfov_deg,
                                  pitch_deg=args.pitch_deg or 0.0)
    elif args.pitch_deg:
        raise ValueError("--pitch-deg needs --altitude-m and --hfov-deg")
    if args.pitch_deg and not 0 <= args.pitch_deg < 85:
        raise ValueError("--pitch-deg must be in [0, 85): 0 = camera pointing straight down")
    model = args.motion_model or ("homography" if args.pitch_deg else None)
    if model:
        cfg = dataclasses.replace(cfg, motion_model=model)
    return cfg


def _print_summary(result, out_paths) -> None:
    s = result.stats
    print(f"target colour       : {result.color}")
    print(f"frames tracked      : {s.frames_tracked}/{s.frames_total} ({s.tracking_ratio:.0%}), "
          f"{s.tracking_gaps} gap(s), {result.reacquisitions} re-acquisition(s)")
    print(f"path length         : {s.path_length_px:.1f} px   displacement {s.displacement_px:.1f} px")
    print(f"speed mean/p95/max  : {s.mean_speed_px_s:.1f} / {s.p95_speed_px_s:.1f} / {s.max_speed_px_s:.1f} px/s (reference plane)")
    m = result.metric_stats
    if m is not None:
        print(f"speed (km/h)        : mean {m.mean_speed_px_s * 3.6:.1f} / p95 {m.p95_speed_px_s * 3.6:.1f} / "
              f"max {m.max_speed_px_s * 3.6:.1f}   path {m.path_length_px:.1f} m")
        print(f"  metric model      : {result.metric_source}; assumes flat ground")
    if result.detector_reacquisitions:
        print(f"detector            : re-found the target {result.detector_reacquisitions} time(s)")
    print(f"camera-induced error: {s.camera_induced_error_pct:+.1f}% path length if camera motion were ignored")
    rej = {k: v for k, v in result.rejections.items() if v}
    if rej:
        print(f"identity checks     : refused {rej} (colour / motion jump / appearance / candidate colour)")
    print(f"processing speed    : {result.processing_fps:.1f} FPS")
    for name, p in out_paths.items():
        print(f"  {name:10s} -> {p}")


def make_display(title: str = "VisionTrack  (q / ESC = stop, space = pause)", max_width: int = 1280):
    """Return a callback that shows annotated frames in a window; it returns True when the user wants to stop."""
    import cv2

    def show(frame) -> bool:
        if frame.shape[1] > max_width:
            scale = max_width / frame.shape[1]
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        try:
            cv2.imshow(title, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):  # pause until space is pressed again
                key = cv2.waitKey(0) & 0xFF
        except cv2.error as exc:
            raise RuntimeError("no display available for --show; run without it") from exc
        return key in (ord("q"), 27)

    return show


class _Detector:
    """Builds the YOLO detector and target gallery lazily, once per command."""

    def __init__(self, args) -> None:
        self.args = args
        self._det = None
        self._gallery = None
        self._ready = False

    def get(self):
        if not self._ready:
            a = self.args
            if not TargetGallery.image_paths(Path(a.target_dir)):
                raise FileNotFoundError(f"no target images in {a.target_dir}/ - put photos of the target car there")
            print(f"loading YOLO model {a.yolo_model} ...")
            self._det = YoloDetector(a.yolo_model, conf=a.detect_conf)
            self._gallery = TargetGallery.from_folder(Path(a.target_dir), self._det)
            print(f"target gallery: {len(self._gallery)} image(s) from {a.target_dir}/")
            self._ready = True
        return self._det, self._gallery


def choose_target(video, args, det: _Detector):
    """Find the target automatically (YOLO + target/ images). Returns ``(bbox, start_frame, detector)``."""
    detector, gallery = det.get()
    match = find_target(read_frames(video), gallery, detector, args.min_similarity, args.min_margin,
                        every=3, max_scan=args.search_frames, on_info=lambda m: print(f"  auto-detect: {m}"))
    if match is None:
        raise TargetNotFound("target not found automatically - add more/clearer images to target/ "
                             "or lower --min-similarity / --min-margin, raise --search-frames")
    print(f"  target found in frame {match.frame} (colour similarity {match.similarity:.2f}, margin {match.margin:.2f})")
    return match.bbox, match.frame, detector


def _process_video(video, roi, args, out: Path, start_frame: int = 0, detector=None):
    cfg = PipelineConfig.from_json(args.config) if args.config else PipelineConfig()
    cfg = apply_scale(cfg, args)
    out.mkdir(parents=True, exist_ok=True)
    annotated = None if args.no_video else str(out / "annotated.mp4")
    display = make_display() if args.show else None
    try:
        result = run_pipeline(video, roi, cfg, annotated, args.max_frames, on_display=display,
                              detector=detector, start_frame=start_frame)
    finally:
        if display is not None:
            import cv2
            cv2.destroyAllWindows()
    _print_summary(result, save_outputs(result, out, args.data_files))
    return result


def cmd_track(args) -> int:
    roi, start, detector = choose_target(args.input, args, _Detector(args))
    _process_video(args.input, roi, args, Path(args.output_dir), start, detector)
    return 0


def find_videos(input_dir: Path) -> List[Path]:
    if not input_dir.is_dir():
        raise FileNotFoundError(f"input folder not found: {input_dir} (create it and put your videos inside)")
    return sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)


def cmd_run(args) -> int:
    """Process every video in the input folder; the target is found automatically from the images in target/."""
    in_dir, out_dir = Path(args.input_dir), Path(args.output_dir)
    videos = find_videos(in_dir)
    if not videos:
        raise FileNotFoundError(f"no videos in {in_dir} (supported: {', '.join(sorted(VIDEO_EXTENSIONS))})")
    done, skipped = 0, 0
    det = _Detector(args)
    for i, video in enumerate(videos, 1):
        print(f"\n[{i}/{len(videos)}] {video.name}: looking for the target from {args.target_dir}/ ...")
        try:
            roi, start, detector = choose_target(video, args, det)
        except TargetNotFound as exc:
            print(f"  skipped: {exc}")
            skipped += 1
            continue
        _process_video(video, roi, args, out_dir / video.stem, start, detector)
        done += 1
    print(f"\nfinished: {done} video(s) processed, {skipped} skipped. Results are in {out_dir}/")
    return 0

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="drivedetect", description="Classical CV tracking and motion analytics for UAV video.")
    p.add_argument("--version", action="version", version=f"drivedetect {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def add_common(sp):
        sp.add_argument("--config", help="JSON file overriding PipelineConfig fields")
        sp.add_argument("--mpp", type=float, help="metres per pixel (enables km/h output)")
        sp.add_argument("--altitude-m", type=float, help="UAV altitude above ground in metres (with --hfov-deg)")
        sp.add_argument("--hfov-deg", type=float, help="camera horizontal field of view in degrees (with --altitude-m)")
        sp.add_argument("--pitch-deg", type=float, default=0.0,
                        help="camera tilt from straight down in degrees (0 = nadir, 45 = oblique); needs --altitude-m/--hfov-deg")
        sp.add_argument("--motion-model", choices=["similarity", "homography"],
                        help="camera-motion model (default: similarity, or homography when --pitch-deg is set)")
        sp.add_argument("--target-dir", default="target", help="folder with images of the target car (default: target)")
        sp.add_argument("--yolo-model", default="yolo11n.pt", help="YOLO weights (downloaded on first use)")
        sp.add_argument("--detect-conf", type=float, default=0.15, help="YOLO confidence threshold")
        sp.add_argument("--search-frames", type=int, default=90, help="how many initial frames to scan for the target")
        sp.add_argument("--min-similarity", type=float, default=0.45, help="minimum colour similarity to accept an automatic match")
        sp.add_argument("--min-margin", type=float, default=0.08, help="required lead over the second-best vehicle")
        sp.add_argument("--max-frames", type=int)
        sp.add_argument("--data-files", action="store_true",
                        help="also write trajectory.csv, stats.json and trajectory.png (default: only video, speed.png, heatmap.png)")
        sp.add_argument("--no-video", action="store_true", help="skip writing the annotated video")
        sp.add_argument("--show", action="store_true", help="show the annotated video live while processing (q/ESC stops, space pauses)")

    r = sub.add_parser("run", help="process all videos in the input folder (target found automatically from target/ via YOLO)")
    r.add_argument("--input-dir", default="input", help="folder containing the videos (default: input)")
    r.add_argument("-o", "--output-dir", default="outputs", help="results go to <output-dir>/<video name>/")
    add_common(r)
    r.set_defaults(func=cmd_run)

    t = sub.add_parser("track", help="track the target from target/ in a single video")
    t.add_argument("input", help="input video file")
    t.add_argument("-o", "--output-dir", default="outputs/run")
    add_common(t)
    t.set_defaults(func=cmd_track)

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

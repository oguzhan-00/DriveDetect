from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence, Tuple
import cv2
import numpy as np
from .color import color_signature, signature_similarity
from .geometry import BBox, bbox_center, clip_bbox

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

@dataclass(frozen=True)
class Detection:
    bbox: BBox  # (x, y, w, h) 
    confidence: float
    label: str = "vehicle"

    @property
    def area(self) -> int:
        return self.bbox[2] * self.bbox[3]

class YoloDetector:

    def __init__(self, model: str = "yolo11n.pt", conf: float = 0.15, imgsz: int = 1280,
                 device: Optional[str] = None) -> None:
        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "YOLO support needs the optional 'ultralytics' package: pip install -e \".[yolo]\" "
                ) from exc
        self._model = YOLO(model)
        self.conf, self.imgsz, self.device = conf, imgsz, device

    def detect(self, frame: np.ndarray) -> List[Detection]:
        res = self._model.predict(frame, conf=self.conf, imgsz=self.imgsz, device=self.device,
                                  classes=list(VEHICLE_CLASSES), verbose=False)[0]
        h, w = frame.shape[:2]
        out: List[Detection] = []
        for (x1, y1, x2, y2), c, k in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(),
                                          res.boxes.cls.cpu().numpy()):
            box = clip_bbox((int(x1), int(y1), int(round(x2 - x1)), int(round(y2 - y1))), w, h)
            if box is not None and box[2] >= 4 and box[3] >= 4:
                out.append(Detection(box, float(c), VEHICLE_CLASSES.get(int(k), "vehicle")))
        return out

class TargetGallery:

    def __init__(self, signatures: Sequence[np.ndarray], names: Sequence[str] = ()) -> None:
        if not len(signatures):
            raise ValueError("target gallery is empty")
        self.signatures = list(signatures)
        self.names = list(names) or [f"target{i}" for i in range(len(signatures))]

    def __len__(self) -> int:
        return len(self.signatures)

    @staticmethod
    def image_paths(folder: Path) -> List[Path]:
        folder = Path(folder)
        if not folder.is_dir():
            return []
        return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)

    @classmethod
    def from_folder(cls, folder: Path, detector=None) -> "TargetGallery":

        paths = cls.image_paths(folder)
        if not paths:
            raise FileNotFoundError(f"no target images in {folder} (supported: {', '.join(sorted(IMAGE_EXTENSIONS))})")
        sigs, names = [], []
        for p in paths:
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]
            box: BBox = (0, 0, w, h)
            if detector is not None:
                dets = detector.detect(img)
                if dets:
                    box = max(dets, key=lambda d: d.area).bbox
            sigs.append(color_signature(img, box))
            names.append(p.name)
        if not sigs:
            raise ValueError(f"none of the images in {folder} could be read")
        return cls(sigs, names)

    def similarity(self, frame: np.ndarray, bbox: BBox) -> float:
        sig = color_signature(frame, bbox)
        return max(signature_similarity(sig, g) for g in self.signatures)

@dataclass(frozen=True)
class Match:
    bbox: BBox
    similarity: float
    margin: float  
    frame: int
    confidence: float

def rank_detections(frame: np.ndarray, detections: Sequence[Detection], score: Callable[[np.ndarray, BBox], float]):
    scored = sorted(((score(frame, d.bbox), d) for d in detections), key=lambda t: -t[0])
    return scored

def pick_candidate(frame: np.ndarray, detections: Sequence[Detection], score: Callable[[np.ndarray, BBox], float],
                   min_similarity: float, min_margin: float, hint: Optional[Tuple[float, float]] = None,
                   radius: Optional[float] = None) -> Optional[Detection]:

    cands = list(detections)
    if hint is not None and radius is not None:
        cands = [d for d in cands if np.hypot(bbox_center(d.bbox)[0] - hint[0], bbox_center(d.bbox)[1] - hint[1]) <= radius]
    if not cands:
        return None
    ranked = rank_detections(frame, cands, score)
    best_s, best = ranked[0]
    second_s = ranked[1][0] if len(ranked) > 1 else 0.0
    if best_s < min_similarity or best_s - second_s < min_margin:
        return None
    return best


def find_target(frames, gallery: TargetGallery, detector, min_similarity: float = 0.45, min_margin: float = 0.08,
                every: int = 3, max_scan: int = 90, on_info: Optional[Callable[[str], None]] = None) -> Optional[Match]:

    found: List[Match] = []
    uncertain = 0
    for n, (idx, frame) in enumerate(frames):
        if n >= max_scan:
            break
        if n % max(1, every):
            continue
        dets = detector.detect(frame)
        if not dets:
            continue
        ranked = rank_detections(frame, dets, gallery.similarity)
        s1, d1 = ranked[0]
        s2 = ranked[1][0] if len(ranked) > 1 else 0.0
        if s1 < min_similarity:
            continue
        if s1 - s2 < min_margin:
            uncertain += 1
            continue
        found.append(Match(d1.bbox, s1, s1 - s2, idx, d1.confidence))
    best = None
    if found:  
        top = max(m.similarity for m in found)
        best = next(m for m in found if m.similarity >= 0.9 * top)
    if best is None and on_info is not None:
        on_info("uncertain: several vehicles match the target colour equally well" if uncertain
                else "no vehicle matches the target images")
    return best

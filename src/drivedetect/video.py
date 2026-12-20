from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Tuple, Union
import cv2
import numpy as np

PathLike = Union[str, Path]

@dataclass(frozen=True)
class VideoMeta:
    width: int
    height: int
    fps: float
    frame_count: int 

def _open(path: PathLike) -> cv2.VideoCapture: #videoyu açma
    if not Path(path).is_file():
        raise FileNotFoundError(f"video not found: {path}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Cannot open video: {path}")
    return cap

def probe(path: PathLike) -> VideoMeta: #video metadata bilgisi alma
    cap = _open(path)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        return VideoMeta(
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=float(fps) if fps and fps > 0 else 30.0,
            frame_count=max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))),
        )
    finally:
        cap.release()

def read_frames(path: PathLike, max_frames: Optional[int] = None,
                start_frame: int = 0) -> Iterator[Tuple[int, np.ndarray]]:
 #hedef arac göründükten sonra
    cap = _open(path)
    try:
        idx = 0
        yielded = 0
        while max_frames is None or yielded < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if idx >= start_frame: # hedef frame sayıına ulaşana kadar
                yield idx, frame
                yielded += 1
            idx += 1
    finally:
        cap.release()

class VideoWriter:

    def __init__(self, path: PathLike, fps: float, size: Tuple[int, int]) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)# cıktı dosyası olusturur
        self.path = str(path)
        self._writer = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), float(fps), tuple(size))
        if not self._writer.isOpened():
            raise RuntimeError(f"Cannot open video writer for {path}")
        self._size = tuple(size)

    def write(self, frame: np.ndarray) -> None:
        if (frame.shape[1], frame.shape[0]) != self._size:
            raise ValueError(f"frame size {frame.shape[1]}x{frame.shape[0]} != writer size {self._size}")
        self._writer.write(frame)

    def close(self) -> None:
        self._writer.release()

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

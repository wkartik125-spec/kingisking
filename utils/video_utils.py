"""OpenCV video helpers: metadata, safe opening, writer creation, resizing."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from utils.file_utils import validate_video_file


@dataclass
class VideoMetadata:
    path: str
    valid: bool
    error: str = ""
    width: int = 0
    height: int = 0
    fps: float = 0.0
    frame_count: int = 0          # 0 when the container does not report it
    duration_s: float = 0.0

    def to_dict(self):
        return asdict(self)


def get_video_metadata(path: Path | str) -> VideoMetadata:
    """Read resolution, FPS, frame count and duration. Never raises: errors are returned."""
    p = Path(path)
    ok, msg = validate_video_file(p)
    if not ok:
        return VideoMetadata(path=str(p), valid=False, error=msg)
    cap = cv2.VideoCapture(str(p))
    try:
        if not cap.isOpened():
            return VideoMetadata(str(p), False, "OpenCV could not open this video (corrupted or unsupported codec).")
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        n = max(n, 0)
        ok_read, first = cap.read()
        if not ok_read or first is None:
            return VideoMetadata(str(p), False, "The video opened but no frame could be read (corrupted file?).")
        if w <= 0 or h <= 0:
            h, w = first.shape[:2]
        duration = (n / fps) if fps > 0 and n > 0 else 0.0
        return VideoMetadata(str(p), True, "", w, h, fps, n, duration)
    finally:
        cap.release()


def open_video(path: Path | str) -> Tuple[Optional[cv2.VideoCapture], VideoMetadata]:
    """Validate then open a video. Returns (capture or None, metadata)."""
    meta = get_video_metadata(path)
    if not meta.valid:
        return None, meta
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        meta.valid, meta.error = False, "OpenCV could not reopen the video."
        return None, meta
    return cap, meta


def make_video_writer(path: Path | str, fps: float, size: Tuple[int, int],
                      codec: str = "mp4v") -> Tuple[Optional[cv2.VideoWriter], str]:
    """Create a VideoWriter, trying the preferred codec and then fallbacks.

    Returns (writer or None, codec_used_or_error_message).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fps = fps if fps and fps > 0 else 25.0
    tried = []
    candidates = [codec] + [c for c in ("mp4v", "XVID", "MJPG") if c != codec]
    for c in candidates:
        out_path = path
        if c in ("XVID", "MJPG") and path.suffix.lower() == ".mp4":
            out_path = path.with_suffix(".avi")
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*c), fps, size)
        if writer.isOpened():
            return writer, f"{c}|{out_path}"
        writer.release()
        tried.append(c)
    return None, f"No usable video codec found (tried {', '.join(tried)})."


def resize_to_width(frame: np.ndarray, target_width: int) -> np.ndarray:
    """Resize keeping aspect ratio. target_width <= 0 means keep the original size."""
    if target_width <= 0:
        return frame
    h, w = frame.shape[:2]
    if w == target_width:
        return frame
    scale = target_width / float(w)
    return cv2.resize(frame, (target_width, max(1, int(round(h * scale)))),
                      interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)


def format_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:d}:{s:02d}"

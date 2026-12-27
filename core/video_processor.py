"""Recorded-video processing: read frames with OpenCV, detect, track, draw, log, export."""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from config.settings import DEFAULT_CLASS_NAMES
from core.detector import Detection, DetectionParams, Detector, ModelNotLoadedError
from core.event_logger import EventLogger
from utils.video_utils import make_video_writer, open_video, resize_to_width
from utils.visualization import draw_detections


class VideoProcessingError(RuntimeError):
    """Raised for unreadable/corrupted videos or an unusable output."""


@dataclass
class RunParams:
    conf: float = 0.35
    iou: float = 0.5
    class_ids: Optional[Sequence[int]] = None
    imgsz: int = 640
    process_width: int = 0
    frame_skip: int = 1
    max_frames: int = 0
    export_video: bool = True
    codec: str = "mp4v"
    track: bool = True
    log_metrics: bool = True
    smooth_window: int = 0


@dataclass
class FrameInfo:
    annotated: np.ndarray
    frame_index: int
    total_frames: int
    processed: int
    fps: float
    latency_ms: float
    frame_counts: Dict[str, int]
    detections: List[Detection]
    session_id: int


@dataclass
class ProcessingSummary:
    session_id: int
    status: str                       # finished | stopped | error
    frames_read: int = 0
    frames_processed: int = 0
    total_detections: int = 0
    per_class: Dict[str, int] = field(default_factory=dict)
    unique_track_ids: int = 0
    avg_fps: float = 0.0
    avg_latency_ms: float = 0.0
    elapsed_s: float = 0.0
    output_video: Optional[str] = None
    message: str = ""
    raw_per_class: Dict[str, int] = field(default_factory=dict)   # model labels before smoothing

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


class VideoProcessor:
    def __init__(self, detector: Detector, logger: EventLogger,
                 class_colors: Optional[Dict[int, tuple]] = None, output_dir: Path | str = "outputs/videos"):
        self.detector = detector
        self.logger = logger
        self.colors = class_colors
        self.output_dir = Path(output_dir)

    def run(self, video_path: Path | str, params: RunParams, model_path: Optional[str] = None,
            progress_cb: Optional[Callable[[FrameInfo], None]] = None,
            stop_event: Optional[threading.Event] = None) -> ProcessingSummary:
        """Process a whole video. Blocking; the UI runs this inside a background thread."""
        if not self.detector.is_loaded:
            raise ModelNotLoadedError("Custom three-class model not loaded. Detection is disabled.")
        token = self.detector.claim_session("video")
        if token is None:
            raise VideoProcessingError(
                "Another detection session (live camera or recorded video) is already running. "
                "Stop it first: both share one model and one tracker.")
        video_path = Path(video_path)
        cap, meta = open_video(video_path)
        if cap is None:
            self.detector.release_session(token)
            raise VideoProcessingError(meta.error)

        # Claimed before start_session so a refused claim leaves no 'running' row behind.
        session_id = self.logger.start_session("video", video_path.name, model_path, params.conf)
        self.detector.reset_tracker()                       # fresh tracker for this session
        det_params = DetectionParams(params.conf, params.iou, params.class_ids, params.imgsz, params.track,
                                    params.smooth_window)
        writer, out_path, status, message = None, None, "finished", ""
        writer_failed = False      # stop retrying a codec that already failed, on every frame
        per_class = {n: 0 for n in DEFAULT_CLASS_NAMES.values()}
        raw_per_class = {n: 0 for n in DEFAULT_CLASS_NAMES.values()}
        track_ids: set = set()
        latencies: List[float] = []
        recent_times: deque = deque(maxlen=20)
        frames_read = processed = total_dets = 0
        t_start = last_t = time.perf_counter()
        try:
            while True:
                if stop_event is not None and stop_event.is_set():
                    status, message = "stopped", "Stopped by user."
                    break
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                frame_idx = frames_read
                frames_read += 1
                if frame_idx % max(1, params.frame_skip) != 0:
                    continue
                if params.max_frames and processed >= params.max_frames:
                    message = ((message + " ") if message else "") + \
                        f"Stopped at the configured limit of {params.max_frames} processed frames."
                    break
                frame = resize_to_width(frame, params.process_width)
                t0 = time.perf_counter()
                dets = self.detector.detect(frame, det_params)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                annotated = draw_detections(frame, dets, self.colors)

                if params.export_video and writer is None and not writer_failed:
                    h, w = annotated.shape[:2]
                    fps_out = (meta.fps or 25.0) / max(1, params.frame_skip)
                    stem = f"{video_path.stem}_annotated_s{session_id}.mp4"
                    writer, info = make_video_writer(self.output_dir / stem, fps_out, (w, h), params.codec)
                    if writer is None:
                        writer_failed = True      # otherwise every frame retries all four codecs
                        message = f"Annotated video export disabled: {info}"
                    else:
                        _, out_path = info.split("|", 1)
                if writer is not None:
                    writer.write(annotated)

                now = time.perf_counter()
                recent_times.append(now - last_t)
                last_t = now
                avg_dt = (sum(recent_times) / len(recent_times)) if recent_times else 0.0
                fps = (1.0 / avg_dt) if avg_dt > 0 else 0.0
                processed += 1
                total_dets += len(dets)
                latencies.append(latency_ms)
                frame_counts: Dict[str, int] = {}
                for d in dets:
                    per_class[d.class_name] = per_class.get(d.class_name, 0) + 1
                    raw_name = d.raw_class_name or d.class_name
                    raw_per_class[raw_name] = raw_per_class.get(raw_name, 0) + 1
                    frame_counts[d.class_name] = frame_counts.get(d.class_name, 0) + 1
                    if d.track_id is not None:
                        track_ids.add(d.track_id)
                self.logger.log_frame(session_id, video_path.name, frame_idx, dets,
                                      (annotated.shape[1], annotated.shape[0]), latency_ms, fps,
                                      params.log_metrics)
                if progress_cb:
                    progress_cb(FrameInfo(annotated, frame_idx, meta.frame_count, processed, fps, latency_ms,
                                          frame_counts, dets, session_id))
        except Exception as exc:  # noqa: BLE001 - record the failure in the session, then re-raise
            status, message = "error", str(exc)
            raise
        finally:
            self.detector.release_session(token)
            cap.release()
            if writer is not None:
                writer.release()
            elapsed = time.perf_counter() - t_start
            self.logger.end_session(
                session_id, status, processed, total_dets,
                avg_fps=(processed / elapsed) if elapsed > 0 and processed else 0.0,
                avg_latency_ms=(sum(latencies) / len(latencies)) if latencies else 0.0,
                output_video=out_path, notes=message or None)
        return ProcessingSummary(
            session_id, status, frames_read, processed, total_dets, per_class, len(track_ids),
            processed / elapsed if elapsed > 0 else 0.0,
            sum(latencies) / len(latencies) if latencies else 0.0, elapsed, out_path, message,
            raw_per_class=raw_per_class)


class VideoJob:
    """Runs VideoProcessor.run in a background thread so Streamlit stays responsive."""

    def __init__(self, processor: VideoProcessor, video_path: Path | str, params: RunParams,
                 model_path: Optional[str] = None):
        self.processor, self.video_path, self.params, self.model_path = processor, video_path, params, model_path
        self.stop_event = threading.Event()
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self.status = "idle"
        self.error: Optional[str] = None
        self.summary: Optional[ProcessingSummary] = None
        self._info: Optional[FrameInfo] = None
        self.started_at = 0.0

    def start(self) -> None:
        self.status, self.started_at = "running", time.time()
        self._thread = threading.Thread(target=self._run, daemon=True, name="video-job")
        self._thread.start()

    def _run(self) -> None:
        try:
            summary = self.processor.run(self.video_path, self.params, self.model_path,
                                         self._on_frame, self.stop_event)
            with self._lock:
                self.summary, self.status = summary, summary.status
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self.error, self.status = str(exc), "error"

    def _on_frame(self, info: FrameInfo) -> None:
        with self._lock:
            self._info = info

    def stop(self) -> None:
        self.stop_event.set()

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def join(self, timeout: Optional[float] = None) -> None:
        if self._thread:
            self._thread.join(timeout)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {"status": self.status, "error": self.error, "summary": self.summary, "info": self._info,
                    "running": self.is_running()}

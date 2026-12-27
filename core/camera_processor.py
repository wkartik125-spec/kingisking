"""Live webcam detection with plain local OpenCV access (no WebRTC, no cloud).

Capture + inference run in a background thread; the UI only reads the latest frame.
Webcam streams are NEVER recorded or saved automatically.
"""
from __future__ import annotations

import os
import threading
import time
from collections import deque
from typing import Any, Callable, Dict, Optional

import cv2

from config.settings import DEFAULT_CLASS_NAMES
from core.detector import DetectionParams, Detector, ModelNotLoadedError
from core.event_logger import EventLogger
from utils.visualization import draw_detections, draw_hud

MAX_CONSECUTIVE_READ_FAILURES = 30
METRICS_EVERY_N_FRAMES = 10


def default_capture_factory(index: int):
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    return cv2.VideoCapture(index, backend)


class CameraWorker:
    def __init__(self, detector: Detector, logger: EventLogger, class_colors: Optional[dict] = None,
                 capture_factory: Callable[[int], Any] = default_capture_factory):
        self.detector, self.logger, self.colors = detector, logger, class_colors
        self.capture_factory = capture_factory
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._cap = None
        self.status = "idle"             # idle | running | stopped | disconnected | error
        self.message = ""
        self._frame = None
        self._fps = 0.0
        self._latency_ms = 0.0
        self._frame_counts: Dict[str, int] = {}
        self._total_counts: Dict[str, int] = {n: 0 for n in DEFAULT_CLASS_NAMES.values()}
        self._frames = 0
        self.session_id: Optional[int] = None
        self._session_token: Optional[int] = None

    # ---- lifecycle --------------------------------------------------------------
    def start(self, camera_index: int, params: DetectionParams, log_events: bool = True,
              model_path: Optional[str] = None) -> bool:
        if self.is_running():
            return True
        if not self.detector.is_loaded:
            self.status, self.message = "error", "Custom three-class model not loaded. Live detection is disabled."
            return False
        try:
            cap = self.capture_factory(camera_index)
        except Exception as exc:  # noqa: BLE001
            self.status, self.message = "error", f"Could not access camera {camera_index}: {exc}"
            return False
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            self.status = "error"
            self.message = (f"Could not open camera index {camera_index}. Check that a webcam is connected, "
                            "not used by another program, and that camera permission is allowed.")
            return False
        self._cap = cap
        self._session_token = self.detector.claim_session("camera")
        if self._session_token is None:
            self._release()
            self.status = "error"
            self.message = ("A recorded-video session is already running. Stop it first: both share "
                            "one model and one tracker.")
            return False
        self._stop.clear()
        self._frames = 0
        self._total_counts = {n: 0 for n in DEFAULT_CLASS_NAMES.values()}
        self._frame = None
        self._frame_counts = {}          # otherwise the UI shows the previous session's
        self._fps = 0.0                  # counts and FPS before the first frame arrives
        self._latency_ms = 0.0
        self.status, self.message = "running", ""
        self.session_id = self.logger.start_session("camera", f"camera:{camera_index}", model_path, params.conf) \
            if log_events else None
        self.detector.reset_tracker()
        self._thread = threading.Thread(target=self._loop, args=(camera_index, params, log_events),
                                        daemon=True, name="camera-worker")
        self._thread.start()
        return True

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
            if self._thread.is_alive():
                # The worker is still blocked inside cap.read(). Releasing the capture here
                # would free it underneath that call; the loop's own finally does it safely
                # once read() returns.
                self.message = ("Camera is still shutting down; the device will be freed when the "
                                "worker stops.")
                return
        self._release()
        if self.status == "running":
            self.status = "stopped"

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _release(self) -> None:
        cap, self._cap = self._cap, None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    # ---- worker loop ----------------------------------------------------------------
    def _loop(self, camera_index: int, params: DetectionParams, log_events: bool) -> None:
        failures, total_dets = 0, 0
        times: deque = deque(maxlen=20)
        last_t = time.perf_counter()
        t_start, latencies = last_t, []
        final_status = "stopped"
        try:
            while not self._stop.is_set():
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    failures += 1
                    if failures >= MAX_CONSECUTIVE_READ_FAILURES:
                        final_status = "disconnected"
                        self.message = "Camera disconnected or stopped sending frames."
                        break
                    time.sleep(0.02)
                    continue
                failures = 0
                t0 = time.perf_counter()
                dets = self.detector.detect(frame, params)
                latency = (time.perf_counter() - t0) * 1000.0
                now = time.perf_counter()
                times.append(now - last_t); last_t = now
                avg_dt = (sum(times) / len(times)) if times else 0.0
                fps = (1.0 / avg_dt) if avg_dt > 0 else 0.0
                counts: Dict[str, int] = {}
                for d in dets:
                    counts[d.class_name] = counts.get(d.class_name, 0) + 1
                annotated = draw_hud(draw_detections(frame, dets, self.colors),
                                     [f"FPS {fps:.1f}  latency {latency:.0f} ms", f"objects in frame: {len(dets)}"])
                with self._lock:
                    self._frame, self._fps, self._latency_ms = annotated, fps, latency
                    self._frame_counts = counts
                    for k, v in counts.items():
                        self._total_counts[k] = self._total_counts.get(k, 0) + v
                    self._frames += 1
                total_dets += len(dets)
                latencies.append(latency)
                if log_events and self.session_id is not None and (dets or self._frames % METRICS_EVERY_N_FRAMES == 0):
                    self.logger.log_frame(self.session_id, f"camera:{camera_index}", self._frames, dets,
                                          (frame.shape[1], frame.shape[0]), latency, fps,
                                          log_metrics=(self._frames % METRICS_EVERY_N_FRAMES == 0))
        except ModelNotLoadedError as exc:
            final_status, self.message = "error", str(exc)
        except Exception as exc:  # noqa: BLE001
            final_status, self.message = "error", f"Camera loop error: {exc}"
        finally:
            self.detector.release_session(self._session_token)
            self._session_token = None
            self._release()                       # always free the webcam
            self.status = final_status
            if log_events and self.session_id is not None:
                elapsed = time.perf_counter() - t_start
                self.logger.end_session(
                    self.session_id, "finished" if final_status == "stopped" else final_status,
                    self._frames, total_dets, (self._frames / elapsed) if elapsed > 0 else 0.0,
                    (sum(latencies) / len(latencies)) if latencies else 0.0, notes=self.message or None)

    # ---- UI access -----------------------------------------------------------------------
    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {"status": self.status, "message": self.message, "frame": self._frame, "fps": self._fps,
                    "latency_ms": self._latency_ms, "frame_counts": dict(self._frame_counts),
                    "total_counts": dict(self._total_counts), "frames": self._frames,
                    "running": self.is_running(), "session_id": self.session_id}

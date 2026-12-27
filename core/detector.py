"""Detector: wraps a local YOLO model (Ultralytics) and returns plain Detection objects.

Design notes
* Heavy libraries (ultralytics / torch) are imported lazily inside `YoloBackend`, so the
  rest of the application (and the unit tests) import fine without them.
* Nothing is ever downloaded. Weights must already be on disk.
* The Detector never invents detections: if no model is loaded it raises ModelNotLoadedError.
"""
from __future__ import annotations

import os
import threading
from collections import deque
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from config.settings import DEFAULT_CLASS_NAMES
from core.tracker import IoUTracker

# A raw detection row from a backend: (x1, y1, x2, y2, confidence, class_id, track_id|None)
RawDet = Tuple[float, float, float, float, float, int, Optional[int]]


class ModelNotLoadedError(RuntimeError):
    pass


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[float, float, float, float]   # x1, y1, x2, y2 in pixels of the processed frame
    track_id: Optional[int] = None
    raw_class_id: Optional[int] = None        # label the model actually predicted (before smoothing)
    raw_class_name: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DetectionParams:
    conf: float = 0.35
    iou: float = 0.5
    class_ids: Optional[Sequence[int]] = None   # None = all classes
    imgsz: int = 640
    track: bool = True
    smooth_window: int = 0                      # 0 = off; N = majority vote over last N frames of a track


def validate_class_names(model_names: Dict[int, str],
                         expected: Dict[int, str] = DEFAULT_CLASS_NAMES) -> Tuple[bool, str]:
    """Check that the model supports exactly the three required classes.

    A general COCO model (80 classes) fails this check on purpose, so it can never be
    presented as a verified Drone/Bird/Helicopter detector.
    """
    try:
        got = {int(k): str(v).strip().lower() for k, v in dict(model_names).items()}
    except (TypeError, ValueError):
        return False, "Model class names could not be read."
    want = {k: v.lower() for k, v in expected.items()}
    if got == want:
        return True, "Class mapping matches {0: Drone, 1: Bird, 2: Helicopter}."
    pretty_got = ", ".join(f"{k}: {v}" for k, v in sorted(got.items())[:6])
    more = " ..." if len(got) > 6 else ""
    return False, ("Class mismatch. Expected {0: Drone, 1: Bird, 2: Helicopter} but the model has "
                   f"{len(got)} class(es): {{{pretty_got}{more}}}. Train a custom three-class model.")


class YoloBackend:
    """Ultralytics YOLO backend. Imported lazily; works fully offline."""

    def __init__(self) -> None:
        self.model = None
        self.device = "cpu"
        self._tracker_cfg: Optional[str] = None

    @staticmethod
    def _prepare_offline_env() -> None:
        # Stop Ultralytics from checking for updates, syncing analytics or downloading.
        os.environ.setdefault("YOLO_OFFLINE", "1")
        os.environ.setdefault("YOLO_AUTOINSTALL", "False")
        os.environ.setdefault("YOLO_VERBOSE", "False")

    def load(self, weights_path: Path, device: str) -> Dict[int, str]:
        self._prepare_offline_env()
        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError as exc:
            raise RuntimeError("The 'ultralytics' package is not installed. "
                               "Run: pip install -r requirements.txt") from exc
        try:  # disable analytics sync if this Ultralytics version supports the setting
            from ultralytics import settings as yolo_settings  # type: ignore
            yolo_settings.update({"sync": False})
        except Exception:
            pass
        self.model = YOLO(str(weights_path))      # local file path: no download is triggered
        self.device = device
        return dict(self.model.names)

    def unload(self) -> None:
        self.model = None
        try:
            import torch  # type: ignore
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def reset_tracker_state(self) -> None:
        pred = getattr(self.model, "predictor", None)
        trackers = getattr(pred, "trackers", None)
        if trackers:
            for t in trackers:
                try:
                    t.reset()
                except Exception:
                    pass
        if self.model is not None:
            # Dropping the predictor guarantees a freshly built tracker on the next call.
            self.model.predictor = None

    def infer(self, frame: np.ndarray, params: DetectionParams, tracker_cfg: Optional[str]) -> List[RawDet]:
        if self.model is None:
            raise ModelNotLoadedError("No model loaded.")
        kwargs = dict(conf=params.conf, iou=params.iou, imgsz=params.imgsz, device=self.device,
                      classes=list(params.class_ids) if params.class_ids is not None else None,
                      verbose=False)
        if params.track and tracker_cfg:
            results = self.model.track(frame, persist=True, tracker=tracker_cfg, **kwargs)
        else:
            results = self.model.predict(frame, **kwargs)
        out: List[RawDet] = []
        if not results:
            return out
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return out
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        ids = boxes.id.cpu().numpy().astype(int) if getattr(boxes, "id", None) is not None else [None] * len(cls)
        for (x1, y1, x2, y2), c, k, tid in zip(xyxy, conf, cls, ids):
            out.append((float(x1), float(y1), float(x2), float(y2), float(c), int(k),
                        int(tid) if tid is not None else None))
        return out


class Detector:
    """High-level detector used by the video and camera processors."""

    def __init__(self, backend: Optional[Any] = None, class_names: Optional[Dict[int, str]] = None,
                 tracker_type: str = "bytetrack", tracker_config: Optional[str] = None):
        self.backend = backend if backend is not None else YoloBackend()
        self.class_names = dict(class_names or DEFAULT_CLASS_NAMES)
        self.tracker_type = tracker_type
        self.tracker_config = tracker_config
        self._iou_tracker = IoUTracker()
        self._lock = threading.Lock()      # camera + UI threads must not use the model at once
        self._votes: Dict[int, deque] = {}  # track id -> recent (raw_class_id, confidence) votes
        self._last_seen: Dict[int, int] = {}
        self._calls = 0
        self.is_loaded = False
        self._session_owner: Optional[str] = None   # only one source may drive the tracker
        self._session_token = 0

    # -- state ------------------------------------------------------------
    @property
    def lock(self) -> threading.Lock:
        """The model lock. ModelManager must hold it to swap or unload weights, or it can
        free the model out from under a forward pass running on the camera thread."""
        return self._lock

    def mark_loaded(self, loaded: bool) -> None:
        self.is_loaded = loaded

    def claim_session(self, owner: str) -> Optional[int]:
        """Reserve the one shared model and tracker for a single source.

        Returns a token, or None if another source already holds it. Without this, starting
        a live camera while a video job runs calls reset_tracker() on the detector the video
        thread is using: ByteTrack ids restart mid-video and two objects end up sharing a
        track_id in the events table.
        """
        with self._lock:
            if self._session_owner is not None:
                return None
            self._session_token += 1
            self._session_owner = owner
            return self._session_token

    def release_session(self, token: Optional[int]) -> None:
        with self._lock:
            if token is not None and token == self._session_token:
                self._session_owner = None

    def reset_tracker(self) -> None:
        """Call once when a NEW session starts (never per frame)."""
        with self._lock:
            self._iou_tracker.reset()
            self._votes.clear()
            self._last_seen.clear()
            self._calls = 0
            reset = getattr(self.backend, "reset_tracker_state", None)
            if callable(reset):
                reset()

    # -- inference ----------------------------------------------------------
    def detect(self, frame: np.ndarray, params: DetectionParams) -> List[Detection]:
        if not self.is_loaded:
            raise ModelNotLoadedError("Custom three-class model not loaded. Detection is disabled.")
        # Read once: the Settings page can rebind tracker_type from another thread mid-frame,
        # which would otherwise run ByteTrack and then overwrite its ids with IoU-fallback ids.
        tracker_type = self.tracker_type
        use_bytetrack = params.track and tracker_type == "bytetrack"
        with self._lock:
            raw = self.backend.infer(
                frame, DetectionParams(params.conf, params.iou, params.class_ids, params.imgsz, use_bytetrack),
                self.tracker_config if use_bytetrack else None)
        dets: List[Detection] = []
        for x1, y1, x2, y2, conf, cid, tid in raw:
            if cid not in self.class_names:
                continue   # ignore anything outside the three target classes
            dets.append(Detection(int(cid), self.class_names[cid], float(conf), (x1, y1, x2, y2), tid,
                                  int(cid), self.class_names[cid]))
        if params.track and tracker_type == "iou_fallback" and dets:
            with self._lock:
                ids = self._iou_tracker.update([d.bbox for d in dets], [d.class_id for d in dets])
            for d, tid in zip(dets, ids):
                d.track_id = tid
        elif params.track and tracker_type == "iou_fallback":
            with self._lock:
                self._iou_tracker.update([], [])      # let existing tracks age
        if params.smooth_window and params.smooth_window > 0:
            self._smooth_labels(dets, int(params.smooth_window))
        return dets

    def _smooth_labels(self, dets: List[Detection], window: int) -> None:
        """Replace each tracked detection's class by the confidence-weighted majority of that
        track's last `window` raw predictions. The raw label stays in raw_class_id/raw_class_name.
        This only calms label flicker; it cannot fix a track the model mislabels most of the time."""
        with self._lock:
            self._calls += 1
            for d in dets:
                if d.track_id is None:
                    continue
                hist = self._votes.get(d.track_id)
                if hist is None or hist.maxlen != window:
                    hist = deque(hist or [], maxlen=window)
                    self._votes[d.track_id] = hist
                hist.append((d.raw_class_id, d.confidence))
                self._last_seen[d.track_id] = self._calls
                scores: Dict[int, float] = {}
                for cid, conf in hist:
                    scores[cid] = scores.get(cid, 0.0) + conf
                best = max(sorted(scores), key=lambda k: scores[k])
                if best != d.class_id:
                    d.class_id, d.class_name = best, self.class_names.get(best, d.class_name)
            if self._calls % 300 == 0:                       # forget tracks not seen for a long time
                for tid in [t for t, c in self._last_seen.items() if self._calls - c > 300]:
                    self._votes.pop(tid, None)
                    self._last_seen.pop(tid, None)

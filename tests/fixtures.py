"""TEST FIXTURES ONLY. Nothing in this file is a real model or a real prediction.

`FakeBackend` imitates the YoloBackend interface with scripted boxes so that the surrounding
pipeline (video reading, tracking, logging, export, camera loop) can be unit-tested without a
trained model or a webcam. It is never imported by the application.
"""
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from config.settings import DEFAULT_CLASS_NAMES


class FakeBackend:
    """Scripted fake: one 'Drone' box moving right each call + a static 'Bird' on every 2nd call."""

    def __init__(self, names=None, fail_on_load=False):
        self.names = dict(names if names is not None else DEFAULT_CLASS_NAMES)
        self.fail_on_load = fail_on_load
        self.loaded = False
        self.unload_calls = 0
        self.reset_calls = 0
        self.calls = 0

    def load(self, path, device):
        if self.fail_on_load:
            raise RuntimeError("scripted load failure")
        self.loaded = True
        return dict(self.names)

    def unload(self):
        self.loaded = False
        self.unload_calls += 1

    def reset_tracker_state(self):
        self.reset_calls += 1

    def infer(self, frame, params, tracker_cfg):
        self.calls += 1
        x = 10 + 3 * self.calls
        rows = [(x, 20, x + 40, 60, 0.90, 0, None)]
        if self.calls % 2 == 0:
            rows.append((200, 100, 240, 130, 0.60, 1, None))
        rows = [r for r in rows if r[4] >= params.conf and (params.class_ids is None or r[5] in params.class_ids)]
        return rows


def make_test_video(path, n_frames=20, size=(320, 240), fps=10, codec="mp4v"):
    """Write a synthetic video (grey background, moving white square) for pipeline tests."""
    w, h = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, (w, h))
    assert writer.isOpened(), "OpenCV cannot write test video with codec " + codec
    for i in range(n_frames):
        frame = np.full((h, w, 3), 90, np.uint8)
        cv2.rectangle(frame, (10 + 3 * i, 20), (50 + 3 * i, 60), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()
    return Path(path)


class FakeCapture:
    """Imitates cv2.VideoCapture for camera tests. No real camera is involved."""

    def __init__(self, opened=True, fail_after=None, size=(160, 120)):
        self._opened, self.fail_after, self.size = opened, fail_after, size
        self.reads = 0
        self.released = threading.Event()

    def isOpened(self):
        return self._opened and not self.released.is_set()

    def read(self):
        time.sleep(0.005)
        self.reads += 1
        if self.fail_after is not None and self.reads > self.fail_after:
            return False, None
        return True, np.full((self.size[1], self.size[0], 3), 60, np.uint8)

    def release(self):
        self.released.set()


def wait_until(predicate, timeout=5.0, step=0.02):
    end = time.time() + timeout
    while time.time() < end:
        if predicate():
            return True
        time.sleep(step)
    return False


def make_services(tmp: Path, backend=None, tracker_type="iou_fallback", load_model=True):
    """Build real Services in a temp folder with a FakeBackend (test fixture)."""
    from core.services import build_services
    backend = backend or FakeBackend()
    models = Path(tmp) / "models"
    models.mkdir(parents=True, exist_ok=True)
    (models / "best.pt").write_bytes(b"TEST-FIXTURE-NOT-A-REAL-MODEL")
    sv = build_services(Path(tmp), auto_load=False, backend=backend)
    sv.detector.tracker_type = tracker_type
    if load_model:
        res = sv.model_manager.load("models/best.pt", "cpu")
        assert res.ok, res.message
    return sv


def temp_dir():
    return tempfile.TemporaryDirectory(prefix="eotd_test_")

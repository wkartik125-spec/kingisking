import unittest
from pathlib import Path

import numpy as np

from core.detector import (Detection, DetectionParams, Detector, ModelNotLoadedError, validate_class_names)
from core.model_manager import ERROR, INVALID_CLASSES, LOADED, NOT_FOUND, ModelManager
from core.tracker import IoUTracker
from tests.fixtures import FakeBackend, temp_dir

FRAME = np.zeros((120, 160, 3), np.uint8)
COCO_LIKE = {i: f"coco_{i}" for i in range(80)}


class ClassValidationTests(unittest.TestCase):
    def test_exact_mapping_ok(self):
        ok, _ = validate_class_names({0: "Drone", 1: "Bird", 2: "Helicopter"})
        self.assertTrue(ok)

    def test_case_insensitive(self):
        self.assertTrue(validate_class_names({0: "drone", 1: "BIRD", 2: "helicopter"})[0])

    def test_coco_model_rejected(self):
        ok, msg = validate_class_names(COCO_LIKE)
        self.assertFalse(ok)
        self.assertIn("80", msg)

    def test_wrong_order_or_missing_class_rejected(self):
        self.assertFalse(validate_class_names({0: "Bird", 1: "Drone", 2: "Helicopter"})[0])
        self.assertFalse(validate_class_names({0: "Drone", 1: "Bird"})[0])

    def test_unreadable_names(self):
        self.assertFalse(validate_class_names(None)[0])


class ModelManagerTests(unittest.TestCase):
    def setUp(self):
        self._tmp = temp_dir()
        self.root = Path(self._tmp.name)
        (self.root / "models").mkdir()

    def tearDown(self):
        self._tmp.cleanup()

    def _mgr(self, backend):
        return ModelManager(self.root, Detector(backend=backend), None)

    def test_missing_weights_gives_clear_message_and_disables_detection(self):
        mgr = self._mgr(FakeBackend())
        res = mgr.load("models/best.pt")
        self.assertFalse(res.ok)
        self.assertEqual(res.status, NOT_FOUND)
        self.assertIn("Custom three-class model not found", res.message)
        self.assertIn("best.pt", res.message)
        self.assertFalse(mgr.is_ready)
        with self.assertRaises(ModelNotLoadedError):
            mgr.detector.detect(FRAME, DetectionParams())

    def test_valid_three_class_model_loads(self):
        (self.root / "models" / "best.pt").write_bytes(b"fixture")
        mgr = self._mgr(FakeBackend())
        res = mgr.load("models/best.pt", "cpu")
        self.assertTrue(res.ok)
        self.assertEqual(mgr.status, LOADED)
        self.assertTrue(mgr.is_ready)
        self.assertEqual(mgr.device, "cpu")

    def test_coco_model_is_rejected_and_unloaded(self):
        (self.root / "models" / "coco.pt").write_bytes(b"fixture")
        backend = FakeBackend(names=COCO_LIKE)
        mgr = self._mgr(backend)
        res = mgr.load("models/coco.pt", "cpu")
        self.assertFalse(res.ok)
        self.assertEqual(res.status, INVALID_CLASSES)
        self.assertFalse(mgr.detector.is_loaded)
        self.assertGreaterEqual(backend.unload_calls, 1)

    def test_loading_error_is_friendly(self):
        (self.root / "models" / "bad.pt").write_bytes(b"x")
        mgr = self._mgr(FakeBackend(fail_on_load=True))
        res = mgr.load("models/bad.pt", "cpu")
        self.assertEqual(res.status, ERROR)
        self.assertIn("Could not load the model", res.message)

    def test_wrong_extension(self):
        (self.root / "models" / "m.onnx").write_bytes(b"x")
        self.assertEqual(self._mgr(FakeBackend()).load("models/m.onnx").status, ERROR)

    def test_unload_and_reload(self):
        (self.root / "models" / "best.pt").write_bytes(b"fixture")
        mgr = self._mgr(FakeBackend())
        mgr.load("models/best.pt", "cpu")
        mgr.unload()
        self.assertFalse(mgr.is_ready)
        self.assertTrue(mgr.reload("cpu").ok)


class DetectorTests(unittest.TestCase):
    def _det(self, **kw):
        d = Detector(backend=FakeBackend(), tracker_type="iou_fallback", **kw)
        d.mark_loaded(True)
        return d

    def test_threshold_and_class_filter(self):
        d = self._det()
        d.detect(FRAME, DetectionParams())                       # call 1: drone only
        both = d.detect(FRAME, DetectionParams())                # call 2: drone + bird
        self.assertEqual({x.class_name for x in both}, {"Drone", "Bird"})
        high = d.detect(FRAME, DetectionParams(conf=0.95))
        self.assertEqual(high, [])
        only_bird = d.detect(FRAME, DetectionParams(class_ids=[1]))
        self.assertEqual({x.class_name for x in only_bird}, {"Bird"})

    def test_unknown_class_ids_are_ignored(self):
        class Odd(FakeBackend):
            def infer(self, frame, params, cfg):
                return [(0, 0, 5, 5, 0.9, 7, None)]
        d = Detector(backend=Odd())
        d.mark_loaded(True)
        self.assertEqual(d.detect(FRAME, DetectionParams()), [])

    def test_reset_tracker_forwards_to_backend(self):
        d = self._det()
        d.reset_tracker()
        self.assertEqual(d.backend.reset_calls, 1)

    def test_iou_fallback_assigns_persistent_ids(self):
        d = self._det()
        ids = [d.detect(FRAME, DetectionParams())[0].track_id for _ in range(5)]
        self.assertEqual(len(set(ids)), 1)
        self.assertIsNotNone(ids[0])


class TrackerTests(unittest.TestCase):
    BOX = (10, 10, 50, 50)

    def test_id_persists_and_new_object_gets_new_id(self):
        t = IoUTracker()
        a = t.update([self.BOX], [0])[0]
        b = t.update([(12, 10, 52, 50)], [0])[0]
        self.assertEqual(a, b)
        c = t.update([(12, 10, 52, 50), (200, 200, 240, 240)], [0, 0])
        self.assertEqual(c[0], a)
        self.assertNotIn(c[1], (a,))

    def test_temporary_loss_keeps_id_but_long_loss_does_not(self):
        t = IoUTracker(max_age=3)
        a = t.update([self.BOX], [0])[0]
        for _ in range(3):
            t.update([], [])
        self.assertEqual(t.update([self.BOX], [0])[0], a)        # within buffer: same ID
        for _ in range(5):
            t.update([], [])
        self.assertNotEqual(t.update([self.BOX], [0])[0], a)     # lost too long: NEW id, no false continuity

    def test_different_classes_do_not_share_ids(self):
        t = IoUTracker()
        ids = t.update([self.BOX, self.BOX], [0, 1])
        self.assertNotEqual(ids[0], ids[1])

    def test_reset_clears_state(self):
        t = IoUTracker()
        t.update([self.BOX], [0])
        t.reset()
        self.assertEqual(t.active_track_ids, [])
        self.assertEqual(t.update([self.BOX], [0])[0], 1)


if __name__ == "__main__":
    unittest.main()


class FlickerBackend(FakeBackend):
    """TEST FIXTURE: one object with a fixed track id whose class label flickers (scripted)."""

    def __init__(self, classes):
        super().__init__()
        self.classes = list(classes)

    def infer(self, frame, params, tracker_cfg):
        cid = self.classes[min(self.calls, len(self.classes) - 1)]
        self.calls += 1
        return [(10, 10, 60, 40, 0.8, cid, 5)]


class LabelSmoothingTests(unittest.TestCase):
    def _run(self, classes, window):
        d = Detector(backend=FlickerBackend(classes), tracker_type="bytetrack")
        d.mark_loaded(True)
        return [d.detect(FRAME, DetectionParams(smooth_window=window))[0] for _ in classes], d

    def test_off_keeps_raw_labels(self):
        out, _ = self._run([0, 0, 1, 0, 1, 1], window=0)
        self.assertEqual([x.class_id for x in out], [0, 0, 1, 0, 1, 1])

    def test_isolated_flips_are_calmed_and_raw_is_kept(self):
        raw = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0]
        out, _ = self._run(raw, window=5)
        self.assertEqual({x.class_id for x in out}, {0})
        self.assertEqual([x.raw_class_id for x in out], raw)
        self.assertEqual(out[3].raw_class_name, "Bird")
        self.assertEqual(out[3].class_name, "Drone")

    def test_label_follows_a_real_long_change(self):
        raw = [0] * 6 + [1] * 12
        out, _ = self._run(raw, window=5)
        self.assertEqual(out[0].class_id, 0)
        self.assertEqual(out[-1].class_id, 1)                 # the track really became 'Bird'
        self.assertNotEqual(out[6].class_id, out[-1].class_id)  # but it did not flip instantly

    def test_reset_clears_votes_and_untracked_objects_are_untouched(self):
        out, d = self._run([0, 0, 0], window=3)
        self.assertTrue(d._votes)
        d.reset_tracker()
        self.assertFalse(d._votes)
        d2 = Detector(backend=FakeBackend(), tracker_type="bytetrack")
        d2.mark_loaded(True)
        for _ in range(3):
            dets = d2.detect(FRAME, DetectionParams(smooth_window=5, track=False))
            self.assertTrue(all(x.raw_class_id == x.class_id for x in dets))

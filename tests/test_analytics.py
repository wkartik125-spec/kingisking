import unittest
from pathlib import Path

import pandas as pd

from core import analytics
from core.detector import Detection
from core.event_logger import EventFilters, EventLogger
from database.database import Database
from tests.fixtures import temp_dir
from utils.metrics import iou, match_detections, precision_recall_f1, yolo_to_xyxy


def d(cls, name, conf, box, tid):
    return Detection(cls, name, conf, box, tid)


class AnalyticsTests(unittest.TestCase):
    def setUp(self):
        self._tmp = temp_dir()
        db = Database(Path(self._tmp.name) / "a.db")
        self.log = EventLogger(db)
        sid = self.log.start_session("video", "x.mp4")
        # drone #1 seen in frames 0,1,2 and 5 (missing 3,4), bird #2 in frame 1, heli (no id) in frame 2
        self.log.log_frame(sid, "x.mp4", 0, [d(0, "Drone", 0.9, (0, 0, 10, 10), 1)], latency_ms=10, fps=50)
        self.log.log_frame(sid, "x.mp4", 1, [d(0, "Drone", 0.8, (2, 0, 12, 10), 1), d(1, "Bird", 0.3, (50, 50, 60, 60), 2)],
                           latency_ms=30, fps=25)
        self.log.log_frame(sid, "x.mp4", 2, [d(0, "Drone", 0.7, (4, 0, 14, 10), 1), d(2, "Helicopter", 0.55, (9, 9, 19, 19), None)],
                           latency_ms=20, fps=33)
        self.log.log_frame(sid, "x.mp4", 5, [d(0, "Drone", 0.6, (10, 0, 20, 10), 1)], latency_ms=40, fps=20)
        self.sid = sid
        self.ev = self.log.get_events(EventFilters(session_id=sid))
        self.fm = self.log.get_frame_metrics(sid)

    def tearDown(self):
        self._tmp.cleanup()

    def test_summary(self):
        s = analytics.summary(self.ev)
        self.assertEqual(s["total_detections"], 6)
        self.assertEqual(s["per_class"], {"Drone": 4, "Bird": 1, "Helicopter": 1})
        self.assertEqual(s["unique_tracks"], 2)
        self.assertAlmostEqual(s["mean_confidence"], (0.9 + 0.8 + 0.3 + 0.7 + 0.55 + 0.6) / 6)

    def test_class_distribution_always_has_three_classes(self):
        dist = analytics.class_distribution(self.ev)
        self.assertEqual(dist["class_name"].tolist(), ["Drone", "Bird", "Helicopter"])
        self.assertEqual(dist["count"].tolist(), [4, 1, 1])
        empty = analytics.class_distribution(self.ev.iloc[0:0])
        self.assertEqual(empty["count"].tolist(), [0, 0, 0])

    def test_confidence_histogram_counts_all(self):
        h = analytics.confidence_histogram(self.ev, bins=10)
        self.assertEqual(int(h["count"].sum()), 6)
        self.assertEqual(len(h), 10)
        self.assertEqual(int(analytics.confidence_histogram(self.ev.iloc[0:0])["count"].sum()), 0)

    def test_over_time(self):
        b = analytics.detections_per_frame_bin(self.ev, bin_size=3)
        self.assertEqual(int(b["count"].sum()), 6)
        self.assertEqual(sorted(b["frame_bin"].unique().tolist()), [0, 3])
        t = analytics.detections_over_time(self.ev, "1min")
        self.assertEqual(int(t["count"].sum()), 6)
        self.assertTrue(analytics.detections_over_time(self.ev.iloc[0:0]).empty)

    def test_track_summary_reports_temporary_loss(self):
        t = analytics.track_summary(self.ev).set_index("track_id")
        self.assertEqual(list(t.index), [1, 2])
        self.assertEqual((t.loc[1, "first_frame"], t.loc[1, "last_frame"], t.loc[1, "span_frames"]), (0, 5, 6))
        self.assertEqual(t.loc[1, "detections"], 4)
        self.assertEqual(t.loc[1, "missing_frames"], 2)
        self.assertEqual(t.loc[2, "missing_frames"], 0)
        self.assertEqual(t.loc[1, "class_name"], "Drone")

    def test_track_paths_centres(self):
        p = analytics.track_paths(self.ev)
        first = p[(p.track_id == 1) & (p.frame_number == 0)].iloc[0]
        self.assertEqual((first.cx, first.cy), (5.0, 5.0))
        self.assertEqual(len(p), 5)                       # the track-less helicopter is excluded

    def test_performance_summary(self):
        p = analytics.performance_summary(self.fm)
        self.assertEqual(p["frames"], 4)
        self.assertAlmostEqual(p["mean_latency_ms"], 25.0)
        self.assertAlmostEqual(p["mean_fps"], (50 + 25 + 33 + 20) / 4)
        self.assertEqual(p["max_latency_ms"], 40.0)
        self.assertEqual(analytics.performance_summary(self.fm.iloc[0:0])["frames"], 0)

    def test_empty_inputs_do_not_crash(self):
        e = self.ev.iloc[0:0]
        self.assertEqual(analytics.summary(e)["total_detections"], 0)
        self.assertTrue(analytics.track_summary(e).empty)
        self.assertTrue(analytics.track_paths(e).empty)


class MetricsTests(unittest.TestCase):
    def test_iou(self):
        self.assertAlmostEqual(iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertAlmostEqual(iou((0, 0, 10, 10), (5, 0, 15, 10)), 50 / 150)
        self.assertEqual(iou((0, 0, 1, 1), (5, 5, 6, 6)), 0.0)

    def test_prf(self):
        r = precision_recall_f1(8, 2, 8)
        self.assertAlmostEqual(r["precision"], 0.8)
        self.assertAlmostEqual(r["recall"], 0.5)
        self.assertAlmostEqual(r["f1"], 2 * 0.8 * 0.5 / 1.3)
        self.assertEqual(precision_recall_f1(0, 0, 0), {"precision": 0.0, "recall": 0.0, "f1": 0.0})

    def test_matching_is_one_to_one_and_class_aware(self):
        gts = [((0, 0, 10, 10), 0), ((100, 100, 110, 110), 1)]
        preds = [((0, 0, 10, 10), 0.9, 0), ((1, 1, 11, 11), 0.8, 0),      # duplicate of the same object
                 ((100, 100, 110, 110), 0.7, 0)]                            # right place, wrong class
        ious, tp, fp, fn = match_detections(preds, gts, 0.5)
        self.assertEqual((tp, fp, fn), (1, 2, 1))
        self.assertAlmostEqual(ious[0], 1.0)

    def test_yolo_to_xyxy(self):
        self.assertEqual(yolo_to_xyxy(0.5, 0.5, 0.5, 0.5, 100, 200), (25.0, 50.0, 75.0, 150.0))


if __name__ == "__main__":
    unittest.main()

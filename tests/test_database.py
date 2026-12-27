import json
import unittest
from pathlib import Path

import pandas as pd

from core.detector import Detection
from core.event_logger import EventFilters, EventLogger
from database.database import Database
from tests.fixtures import temp_dir


def det(cls=0, name="Drone", conf=0.9, box=(10, 10, 50, 50), tid=None):
    return Detection(cls, name, conf, box, tid)


class DatabaseTests(unittest.TestCase):
    def setUp(self):
        self._tmp = temp_dir()
        self.db = Database(Path(self._tmp.name) / "t.db")
        self.log = EventLogger(self.db)

    def tearDown(self):
        self._tmp.cleanup()

    def test_initialisation_creates_tables(self):
        names = self.db.table_names()
        for t in ("settings", "sessions", "events", "frame_metrics", "dataset_reports", "model_records"):
            self.assertIn(t, names)

    def test_initialise_twice_is_safe(self):
        self.db.initialize()
        self.assertIn("events", self.db.table_names())

    def test_event_logging_stores_all_fields(self):
        sid = self.log.start_session("video", "clip.mp4", "models/best.pt", 0.4)
        n = self.log.log_frame(sid, "clip.mp4", 7, [det(tid=3), det(1, "Bird", 0.5, (1, 2, 3, 4))],
                               (640, 480), latency_ms=12.5, fps=20.0)
        self.assertEqual(n, 2)
        ev = self.log.get_events(EventFilters(session_id=sid))
        self.assertEqual(len(ev), 2)
        row = ev[ev.class_name == "Drone"].iloc[0]
        self.assertEqual((row.frame_number, row.track_id, row.frame_width), (7, 3, 640))
        self.assertAlmostEqual(row.confidence, 0.9)
        self.assertEqual((row.x1, row.y1, row.x2, row.y2), (10, 10, 50, 50))
        self.assertEqual(len(self.log.get_frame_metrics(sid)), 1)
        self.assertEqual(self.log.counts()["per_class"], {"Drone": 1, "Bird": 1})

    def test_filters(self):
        s1 = self.log.start_session("video", "a.mp4")
        s2 = self.log.start_session("video", "b.mp4")
        self.log.log_frame(s1, "a.mp4", 1, [det()], log_metrics=False)
        self.log.log_frame(s2, "b.mp4", 1, [det(2, "Helicopter", 0.7)], log_metrics=False)
        self.assertEqual(len(self.log.get_events(EventFilters(session_id=s1))), 1)
        self.assertEqual(len(self.log.get_events(EventFilters(class_names=["Helicopter"]))), 1)
        self.assertEqual(len(self.log.get_events(EventFilters(source_search="b.m"))), 1)
        today = pd.Timestamp.now().strftime("%Y-%m-%d")
        self.assertEqual(len(self.log.get_events(EventFilters(date_from=today, date_to=today))), 2)
        self.assertEqual(len(self.log.get_events(EventFilters(date_from="2000-01-01", date_to="2000-01-02"))), 0)
        self.assertEqual(len(self.log.get_events(EventFilters(min_confidence=0.8))), 1)

    def test_csv_export(self):
        sid = self.log.start_session("video", "a.mp4")
        self.log.log_frame(sid, "a.mp4", 1, [det(), det(1, "Bird", 0.4)], log_metrics=False)
        out = Path(self._tmp.name) / "out" / "e.csv"
        self.assertEqual(self.log.export_csv(out), 2)
        df = pd.read_csv(out)
        self.assertEqual(len(df), 2)
        for col in ("session_id", "timestamp", "frame_number", "class_name", "confidence", "x1", "track_id"):
            self.assertIn(col, df.columns)

    def test_json_export(self):
        sid = self.log.start_session("video", "a.mp4")
        self.log.log_frame(sid, "a.mp4", 4, [det(tid=9)], log_metrics=False)
        out = Path(self._tmp.name) / "e.json"
        self.assertEqual(self.log.export_json(out, EventFilters(session_id=sid), extra={"k": 1}), 1)
        data = json.loads(out.read_text())
        self.assertEqual(data["count"], 1)
        self.assertEqual(data["events"][0]["track_id"], 9)
        self.assertEqual(data["k"], 1)
        self.assertIn("require human verification", data["disclaimer"])

    def test_deletion_and_cascade(self):
        sid = self.log.start_session("video", "a.mp4")
        self.log.log_frame(sid, "a.mp4", 1, [det()], latency_ms=5, log_metrics=True)
        self.log.delete_session(sid)
        self.assertEqual(self.log.counts()["detections"], 0)
        self.assertEqual(len(self.log.get_frame_metrics()), 0)
        s2 = self.log.start_session("video", "b.mp4")
        self.log.log_frame(s2, "b.mp4", 1, [det(), det(1, "Bird")], log_metrics=False)
        self.assertEqual(self.log.delete_events(EventFilters(class_names=["Bird"])), 1)
        self.log.delete_all()
        self.assertEqual(self.log.counts(), {"sessions": 0, "detections": 0, "per_class": {}})

    def test_retention_prune(self):
        sid = self.log.start_session("video", "old.mp4")
        self.db.execute("UPDATE sessions SET started_at='2000-01-01T00:00:00.000' WHERE id=?", (sid,))
        keep = self.log.start_session("video", "new.mp4")
        self.assertEqual(self.log.prune_older_than(30), 1)
        self.assertEqual(self.log.counts()["sessions"], 1)
        self.assertEqual(self.log.prune_older_than(0), 0)
        self.assertIsNotNone(keep)

    def test_session_end_summary(self):
        sid = self.log.start_session("camera", "camera:0")
        self.log.end_session(sid, "finished", 10, 4, 12.0, 30.0)
        row = self.log.list_sessions().iloc[0]
        self.assertEqual((row.status, row.frames_processed, row.total_detections), ("finished", 10, 4))


if __name__ == "__main__":
    unittest.main()


class RawLabelAndMigrationTests(unittest.TestCase):
    def test_raw_label_is_logged_and_exported(self):
        with temp_dir() as tmp:
            log = EventLogger(Database(Path(tmp) / "r.db"))
            sid = log.start_session("video", "v.mp4")
            smoothed = Detection(2, "Helicopter", 0.5, (1, 1, 9, 9), 4, 1, "Bird")
            log.log_frame(sid, "v.mp4", 3, [smoothed], log_metrics=False)
            ev = log.get_events()
            self.assertEqual((ev.iloc[0].class_name, ev.iloc[0].raw_class_name), ("Helicopter", "Bird"))
            out = Path(tmp) / "e.csv"
            log.export_csv(out)
            self.assertIn("raw_class_name", pd.read_csv(out).columns)

    def test_old_database_without_the_column_is_upgraded(self):
        import sqlite3
        with temp_dir() as tmp:
            path = Path(tmp) / "old.db"
            conn = sqlite3.connect(path)
            conn.executescript(
                "CREATE TABLE sessions(id INTEGER PRIMARY KEY AUTOINCREMENT, source_type TEXT NOT NULL, "
                "source_name TEXT NOT NULL, started_at TEXT NOT NULL, ended_at TEXT, status TEXT NOT NULL DEFAULT 'running', "
                "model_path TEXT, conf_threshold REAL, frames_processed INTEGER DEFAULT 0, total_detections INTEGER DEFAULT 0, "
                "avg_fps REAL, avg_latency_ms REAL, output_video TEXT, notes TEXT);"
                "CREATE TABLE events(id INTEGER PRIMARY KEY AUTOINCREMENT, session_id INTEGER NOT NULL, timestamp TEXT NOT NULL, "
                "source_name TEXT NOT NULL, frame_number INTEGER NOT NULL, class_id INTEGER NOT NULL, class_name TEXT NOT NULL, "
                "confidence REAL NOT NULL, x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL, "
                "frame_width INTEGER, frame_height INTEGER, track_id INTEGER);"
                "INSERT INTO sessions(source_type, source_name, started_at) VALUES('video','old.mp4','2026-01-01T00:00:00');"
                "INSERT INTO events(session_id, timestamp, source_name, frame_number, class_id, class_name, confidence, x1, y1, x2, y2) "
                "VALUES(1,'2026-01-01T00:00:01','old.mp4',1,1,'Bird',0.9,0,0,5,5);")
            conn.commit(); conn.close()
            db = Database(path)                                   # must not crash or lose the old row
            ev = EventLogger(db).get_events()
            self.assertEqual(len(ev), 1)
            self.assertIn("raw_class_name", ev.columns)
            self.assertTrue(pd.isna(ev.iloc[0].raw_class_name))

import threading
import unittest
from pathlib import Path

import cv2

from core.camera_processor import CameraWorker
from core.detector import DetectionParams, ModelNotLoadedError
from core.event_logger import EventFilters
from core.video_processor import RunParams, VideoJob, VideoProcessingError
from tests.fixtures import FakeCapture, make_services, make_test_video, temp_dir, wait_until
from utils.file_utils import safe_filename, unique_path, validate_local_file, validate_video_file
from utils.video_utils import format_duration, get_video_metadata, make_video_writer, resize_to_width


class VideoMetadataTests(unittest.TestCase):
    def setUp(self):
        self._tmp = temp_dir()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_metadata_of_valid_video(self):
        v = make_test_video(self.tmp / "ok.mp4", n_frames=20, size=(320, 240), fps=10)
        m = get_video_metadata(v)
        self.assertTrue(m.valid, m.error)
        self.assertEqual((m.width, m.height), (320, 240))
        self.assertAlmostEqual(m.fps, 10, delta=0.5)
        self.assertEqual(m.frame_count, 20)
        self.assertAlmostEqual(m.duration_s, 2.0, delta=0.2)

    def test_corrupted_video_handled_gracefully(self):
        bad = self.tmp / "bad.mp4"
        bad.write_bytes(b"this is not a video" * 50)
        m = get_video_metadata(bad)
        self.assertFalse(m.valid)
        self.assertTrue(m.error)

    def test_unsupported_missing_and_empty(self):
        (self.tmp / "a.txt").write_text("x")
        self.assertFalse(get_video_metadata(self.tmp / "a.txt").valid)
        self.assertFalse(get_video_metadata(self.tmp / "missing.mp4").valid)
        (self.tmp / "e.mp4").write_bytes(b"")
        self.assertIn("empty", get_video_metadata(self.tmp / "e.mp4").error)

    def test_supported_extensions(self):
        for ext in (".mp4", ".avi", ".mov", ".mkv", ".MP4"):
            p = self.tmp / f"v{ext}"
            p.write_bytes(b"x")
            self.assertTrue(validate_video_file(p)[0], ext)
        (self.tmp / "v.wmv").write_bytes(b"x")
        self.assertFalse(validate_video_file(self.tmp / "v.wmv")[0])

    def test_local_file_validation_and_names(self):
        f = self.tmp / "m.pt"
        f.write_bytes(b"x")
        self.assertTrue(validate_local_file(f, [".pt"])[0])
        self.assertFalse(validate_local_file(f, [".onnx"])[0])
        self.assertFalse(validate_local_file(self.tmp / "nope.pt")[0])
        self.assertEqual(safe_filename("../../etc/pass wd.mp4"), "pass_wd.mp4")
        (self.tmp / "x.mp4").write_bytes(b"1")
        self.assertEqual(unique_path(self.tmp, "x.mp4").name, "x_1.mp4")

    def test_resize_writer_and_duration(self):
        frame = cv2.imread  # noqa: F841 (keep import used)
        import numpy as np
        img = np.zeros((240, 320, 3), np.uint8)
        self.assertEqual(resize_to_width(img, 160).shape[:2], (120, 160))
        self.assertIs(resize_to_width(img, 0), img)
        writer, info = make_video_writer(self.tmp / "w.mp4", 10, (320, 240))
        self.assertIsNotNone(writer, info)
        writer.write(img)
        writer.release()
        self.assertEqual(format_duration(75), "1:15")


class VideoProcessingTests(unittest.TestCase):
    def setUp(self):
        self._tmp = temp_dir()
        self.tmp = Path(self._tmp.name)
        self.sv = make_services(self.tmp)
        self.video = make_test_video(self.tmp / "clip.mp4", n_frames=20)

    def tearDown(self):
        self._tmp.cleanup()

    def test_full_pipeline_logs_tracks_and_exports(self):
        seen = []
        summary = self.sv.video_processor.run(self.video, RunParams(export_video=True), "models/best.pt",
                                              progress_cb=seen.append)
        self.assertEqual(summary.status, "finished")
        self.assertEqual(summary.frames_processed, 20)
        self.assertEqual(len(seen), 20)
        self.assertEqual(summary.per_class["Drone"], 20)
        self.assertEqual(summary.per_class["Bird"], 10)
        self.assertEqual(summary.unique_track_ids, 2)                 # one drone track, one bird track
        ev = self.sv.logger.get_events(EventFilters(session_id=summary.session_id))
        self.assertEqual(len(ev), 30)
        self.assertEqual(ev[ev.class_name == "Drone"].track_id.nunique(), 1)
        out = Path(summary.output_video)
        self.assertTrue(out.exists())
        cap = cv2.VideoCapture(str(out))
        self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 20)
        cap.release()
        csv_path, json_path = self.tmp / "e.csv", self.tmp / "e.json"
        self.assertEqual(self.sv.logger.export_csv(csv_path, EventFilters(session_id=summary.session_id)), 30)
        self.assertEqual(self.sv.logger.export_json(json_path), 30)
        row = self.sv.logger.list_sessions().iloc[0]
        self.assertEqual(row.status, "finished")
        self.assertEqual(row.frames_processed, 20)

    def test_tracker_state_resets_between_sessions(self):
        p = RunParams(export_video=False)
        self.sv.video_processor.run(self.video, p)
        self.sv.video_processor.run(self.video, p)
        ev = self.sv.logger.get_events()
        for sid, g in ev.groupby("session_id"):
            self.assertEqual(sorted(g.track_id.unique().tolist()), [1, 2], f"session {sid}")
        self.assertEqual(self.sv.detector.backend.reset_calls, 2)

    def test_frame_skip_and_max_frames_and_resize(self):
        s = self.sv.video_processor.run(self.video, RunParams(frame_skip=5, export_video=False))
        self.assertEqual(s.frames_processed, 4)
        s = self.sv.video_processor.run(self.video, RunParams(max_frames=7, export_video=False, process_width=160))
        self.assertEqual(s.frames_processed, 7)
        ev = self.sv.logger.get_events(EventFilters(session_id=s.session_id))
        self.assertEqual(int(ev.frame_width.iloc[0]), 160)

    def test_class_filter(self):
        s = self.sv.video_processor.run(self.video, RunParams(class_ids=[1], export_video=False))
        self.assertEqual(s.per_class["Drone"], 0)
        self.assertGreater(s.per_class["Bird"], 0)

    def test_stop_event(self):
        stop = threading.Event()
        stop.set()
        s = self.sv.video_processor.run(self.video, RunParams(export_video=False), stop_event=stop)
        self.assertEqual(s.status, "stopped")
        self.assertEqual(s.frames_processed, 0)

    def test_corrupted_video_raises_and_creates_no_session(self):
        bad = self.tmp / "bad.mp4"
        bad.write_bytes(b"garbage" * 100)
        with self.assertRaises(VideoProcessingError):
            self.sv.video_processor.run(bad, RunParams())
        self.assertEqual(self.sv.logger.counts()["sessions"], 0)

    def test_no_model_means_no_processing_and_no_fake_detections(self):
        self.sv.model_manager.unload()
        with self.assertRaises(ModelNotLoadedError):
            self.sv.video_processor.run(self.video, RunParams())
        self.assertEqual(self.sv.logger.counts()["detections"], 0)

    def test_background_job_and_resource_cleanup(self):
        job = VideoJob(self.sv.video_processor, self.video, RunParams(export_video=False))
        job.start()
        self.assertTrue(wait_until(lambda: not job.is_running(), 10))
        snap = job.snapshot()
        self.assertEqual(snap["status"], "finished")
        self.assertIsNotNone(snap["info"])
        # the video file must be released: it can be deleted/renamed straight away
        self.video.rename(self.video.with_name("renamed.mp4"))

    def test_job_reports_error_for_bad_video(self):
        bad = self.tmp / "bad.avi"
        bad.write_bytes(b"x" * 200)
        job = VideoJob(self.sv.video_processor, bad, RunParams())
        job.start()
        job.join(5)
        self.assertEqual(job.snapshot()["status"], "error")
        self.assertTrue(job.snapshot()["error"])


class CameraWorkerTests(unittest.TestCase):
    """Uses FakeCapture: the real webcam is NOT tested here (see README: live camera unverified)."""

    def setUp(self):
        self._tmp = temp_dir()
        self.sv = make_services(Path(self._tmp.name))

    def tearDown(self):
        self._tmp.cleanup()

    def _worker(self, cap):
        return CameraWorker(self.sv.detector, self.sv.logger, self.sv.class_colors, lambda i: cap)

    def test_runs_counts_and_releases_on_stop(self):
        cap = FakeCapture()
        w = self._worker(cap)
        self.assertTrue(w.start(0, DetectionParams(), True))
        self.assertTrue(wait_until(lambda: w.snapshot()["frames"] >= 5))
        snap = w.snapshot()
        self.assertIsNotNone(snap["frame"])
        self.assertGreater(snap["total_counts"]["Drone"], 0)
        w.stop()
        self.assertTrue(cap.released.is_set())
        self.assertFalse(w.is_running())
        self.assertEqual(w.status, "stopped")
        self.assertEqual(self.sv.logger.list_sessions().iloc[0].source_name, "camera:0")

    def test_disconnect_is_detected_and_camera_released(self):
        cap = FakeCapture(fail_after=3)
        w = self._worker(cap)
        w.start(0, DetectionParams(), False)
        self.assertTrue(wait_until(lambda: w.status == "disconnected", 10))
        self.assertTrue(cap.released.is_set())
        self.assertIn("disconnected", w.message.lower())

    def test_unopenable_camera_gives_helpful_error(self):
        cap = FakeCapture(opened=False)
        w = self._worker(cap)
        self.assertFalse(w.start(3, DetectionParams(), False))
        self.assertEqual(w.status, "error")
        self.assertIn("camera index 3", w.message)
        self.assertTrue(cap.released.is_set())

    def test_no_model_disables_camera_detection(self):
        self.sv.model_manager.unload()
        w = self._worker(FakeCapture())
        self.assertFalse(w.start(0, DetectionParams(), False))
        self.assertIn("not loaded", w.message)

    def test_no_recording_files_are_written(self):
        before = set(Path(self._tmp.name).rglob("*.mp4")) | set(Path(self._tmp.name).rglob("*.avi"))
        w = self._worker(FakeCapture())
        w.start(0, DetectionParams(), True)
        wait_until(lambda: w.snapshot()["frames"] >= 3)
        w.stop()
        after = set(Path(self._tmp.name).rglob("*.mp4")) | set(Path(self._tmp.name).rglob("*.avi"))
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()


class SmoothingPipelineTests(unittest.TestCase):
    def test_summary_reports_raw_and_smoothed_counts(self):
        with temp_dir() as tmp:
            sv = make_services(Path(tmp))
            sv.detector.tracker_type = "bytetrack"          # use the backend's own ids

            class Flick(type(sv.detector.backend)):
                def infer(self, frame, params, cfg):
                    self.calls += 1
                    return [(5, 5, 50, 50, 0.8, 1 if self.calls % 5 == 0 else 0, 7)]
            fb = Flick()
            fb.loaded = True
            sv.detector.backend = fb
            video = make_test_video(Path(tmp) / "v.mp4", 20)
            plain = sv.video_processor.run(video, RunParams(export_video=False))
            smooth = sv.video_processor.run(video, RunParams(export_video=False, smooth_window=7))
            self.assertEqual(plain.per_class["Bird"], 4)
            self.assertEqual(smooth.raw_per_class["Bird"], 4)         # raw label kept
            self.assertEqual(smooth.per_class["Bird"], 0)             # flicker calmed
            self.assertEqual(smooth.per_class["Drone"], 20)

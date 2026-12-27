import os
import unittest
from pathlib import Path

from config.settings import (DEFAULT_CLASS_NAMES, AppSettings, ProjectPaths, get_project_root, load_classes,
                             load_settings, save_settings)
from database.database import Database
from tests.fixtures import temp_dir

ROOT = Path(__file__).resolve().parent.parent


class ConfigTests(unittest.TestCase):
    def test_class_mapping_is_fixed(self):
        self.assertEqual(DEFAULT_CLASS_NAMES, {0: "Drone", 1: "Bird", 2: "Helicopter"})

    def test_classes_yaml_matches_default_mapping(self):
        names, colors = load_classes(ROOT / "config" / "classes.yaml")
        self.assertEqual(names, DEFAULT_CLASS_NAMES)
        self.assertEqual(set(colors), {0, 1, 2})

    def test_defaults_and_validation_clamp(self):
        s = AppSettings(conf_threshold=5, frame_skip=0, tracker_type="nope", selected_classes=[0, 9])
        notes = s.validate()
        self.assertEqual(s.conf_threshold, 0.99)
        self.assertEqual(s.frame_skip, 1)
        self.assertEqual(s.tracker_type, "bytetrack")
        self.assertEqual(s.selected_classes, [0])
        self.assertTrue(len(notes) >= 3)

    def test_default_offline_mode_on(self):
        self.assertTrue(AppSettings().offline_mode)
        self.assertEqual(AppSettings().model_path, "models/best.pt")

    def test_settings_roundtrip_in_sqlite(self):
        with temp_dir() as tmp:
            db = Database(Path(tmp) / "x.db")
            # Defaults when the table is empty. 0.45 is the measured default that pairs with
            # imgsz 1280; see the comment on AppSettings in config/settings.py.
            self.assertEqual(load_settings(db).conf_threshold, 0.45)
            self.assertEqual(load_settings(db).imgsz, 1280)
            s = AppSettings(conf_threshold=0.6, camera_index=2, selected_classes=[1, 2], offline_mode=False)
            save_settings(db, s)
            loaded = load_settings(db)
            self.assertEqual(loaded.conf_threshold, 0.6)
            self.assertEqual(loaded.camera_index, 2)
            self.assertEqual(loaded.selected_classes, [1, 2])
            self.assertFalse(loaded.offline_mode)

    def test_unknown_keys_are_ignored(self):
        s = AppSettings.from_dict({"conf_threshold": 0.5, "legacy_key": 1})
        self.assertEqual(s.conf_threshold, 0.5)

    def test_project_root_env_override_and_directories(self):
        with temp_dir() as tmp:
            os.environ["EOTD_ROOT"] = tmp
            try:
                self.assertEqual(get_project_root(), Path(tmp).resolve())
            finally:
                del os.environ["EOTD_ROOT"]
            paths = ProjectPaths(Path(tmp))
            paths.ensure()
            for d in (paths.models_dir, paths.raw_dir, paths.videos_dir, paths.reports_dir, paths.exports_dir):
                self.assertTrue(d.is_dir())


if __name__ == "__main__":
    unittest.main()


class SmoothWindowSettingTest(unittest.TestCase):
    def test_default_off_and_clamped(self):
        self.assertEqual(AppSettings().smooth_window, 0)
        s = AppSettings(smooth_window=9999)
        s.validate()
        self.assertEqual(s.smooth_window, 300)

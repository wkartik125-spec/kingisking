import csv
import unittest
from pathlib import Path

import cv2
import numpy as np
import yaml

from core import dataset_manager as dm
from tests.fixtures import make_test_video, temp_dir


def write_img(path, color=100):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((48, 64, 3), color, np.uint8))


def write_lbl(path, *lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


class DatasetValidationTests(unittest.TestCase):
    def setUp(self):
        self._tmp = temp_dir()
        self.root = Path(self._tmp.name) / "ds"

    def tearDown(self):
        self._tmp.cleanup()

    def test_clean_dataset_counts_classes(self):
        for i, cls in enumerate([0, 1, 2]):
            write_img(self.root / "images/train" / f"a{i}.jpg")
            write_lbl(self.root / "labels/train" / f"a{i}.txt", f"{cls} 0.5 0.5 0.2 0.2")
        write_img(self.root / "images/val/bg.jpg")
        write_lbl(self.root / "labels/val/bg.txt")                       # empty label = background
        rep = dm.validate_dataset(self.root)
        self.assertEqual(rep.image_count, 4)
        self.assertEqual(rep.class_counts, {"Drone": 1, "Bird": 1, "Helicopter": 1})
        self.assertEqual(rep.empty_label_files, 1)
        self.assertEqual(rep.issues_count, 0)
        self.assertEqual(rep.images_per_split, {"train": 3, "val": 1})

    def test_detects_all_kinds_of_problems(self):
        write_img(self.root / "images/train/missing.jpg")                                   # no label
        write_img(self.root / "images/train/badclass.jpg")
        write_lbl(self.root / "labels/train/badclass.txt", "5 0.5 0.5 0.2 0.2")             # class 5
        write_img(self.root / "images/train/badbox.jpg")
        write_lbl(self.root / "labels/train/badbox.txt", "0 1.5 0.5 0.2 0.2", "0 0.5 0.5 0 0.2",
                  "0 0.5 0.5 0.2", "0 0.95 0.5 0.4 0.2", "0 a b c d")
        (self.root / "images/train").joinpath("broken.jpg").write_bytes(b"not an image")    # unusable image
        write_lbl(self.root / "labels/train/broken.txt", "0 0.5 0.5 0.2 0.2")
        write_lbl(self.root / "labels/train/orphan.txt", "0 0.5 0.5 0.2 0.2")               # no image
        rep = dm.validate_dataset(self.root)
        self.assertEqual(rep.missing_labels, [str(Path("images/train/missing.jpg"))])
        self.assertEqual(len(rep.invalid_class_ids), 1)
        self.assertEqual(len(rep.invalid_boxes), 5)
        self.assertEqual(len(rep.unreadable_images), 1)
        self.assertEqual(len(rep.orphan_labels), 1)
        self.assertTrue(any("Drone" not in w and "class" in w for w in rep.warnings))     # missing-class warnings

    def test_skip_image_check(self):
        (self.root / "images/train").mkdir(parents=True)
        (self.root / "images/train/broken.jpg").write_bytes(b"x")
        write_lbl(self.root / "labels/train/broken.txt", "0 0.5 0.5 0.2 0.2")
        self.assertEqual(dm.validate_dataset(self.root, check_images=False).unreadable_images, [])

    def test_missing_folder_and_empty_dataset(self):
        self.assertIn("not found", dm.validate_dataset(self.root / "nope").warnings[0])
        (self.root / "images").mkdir(parents=True)
        self.assertIn("No images found.", dm.validate_dataset(self.root).warnings)

    def test_leakage_between_splits_is_reported(self):
        write_img(self.root / "images/train/vidA__f000001.jpg")
        write_lbl(self.root / "labels/train/vidA__f000001.txt", "0 0.5 0.5 0.2 0.2")
        write_img(self.root / "images/val/vidA__f000090.jpg")
        write_lbl(self.root / "labels/val/vidA__f000090.txt", "0 0.5 0.5 0.2 0.2")
        rep = dm.validate_dataset(self.root)
        self.assertTrue(rep.leakage_groups)
        self.assertIn("vidA", rep.leakage_groups[0])

    def test_report_files_and_yaml(self):
        write_img(self.root / "images/train/a.jpg")
        write_lbl(self.root / "labels/train/a.txt", "1 0.5 0.5 0.2 0.2")
        write_img(self.root / "images/val/b.jpg")
        write_lbl(self.root / "labels/val/b.txt", "2 0.5 0.5 0.2 0.2")
        rep = dm.validate_dataset(self.root)
        jp, cp = dm.save_report(rep, Path(self._tmp.name) / "rep")
        self.assertTrue(jp.exists())
        with open(cp) as fh:
            self.assertGreater(len(list(csv.reader(fh))), 3)
        y = dm.create_dataset_yaml(self.root, Path(self._tmp.name) / "d.yaml")
        data = yaml.safe_load(y.read_text())
        self.assertEqual(data["names"], {0: "Drone", 1: "Bird", 2: "Helicopter"})
        self.assertEqual(data["train"], "images/train")
        self.assertNotIn("test", data)


class DatasetToolsTests(unittest.TestCase):
    def setUp(self):
        self._tmp = temp_dir()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_import_local_files(self):
        src = self.tmp / "src"
        write_img(src / "a.jpg")
        write_lbl(src / "a.txt", "0 0.5 0.5 0.2 0.2")
        write_img(src / "b.png")
        r = dm.import_local_files(src, self.tmp / "ds", "val")
        self.assertEqual(r, {"images_copied": 2, "labels_copied": 1, "skipped_existing": 0})
        self.assertEqual(dm.import_local_files(src, self.tmp / "ds", "val")["skipped_existing"], 2)
        with self.assertRaises(ValueError):
            dm.import_local_files(src, self.tmp / "ds", "bogus")
        with self.assertRaises(FileNotFoundError):
            dm.import_local_files(self.tmp / "none", self.tmp / "ds")

    def test_extract_frames_names_and_metadata(self):
        v = make_test_video(self.tmp / "flight1.mp4", n_frames=20, fps=10)
        r = dm.extract_frames(v, self.tmp / "frames", every_n=5)
        self.assertEqual(r["frames_saved"], 4)
        self.assertEqual(r["frames_read"], 20)
        names = sorted(p.name for p in (self.tmp / "frames").glob("*.jpg"))
        self.assertEqual(names[0], "flight1__f000000.jpg")
        with open(self.tmp / "frames" / "frames_index.csv") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(rows[1]["source_video"], "flight1.mp4")
        self.assertEqual(rows[1]["frame_index"], "5")
        with self.assertRaises(ValueError):
            dm.extract_frames(self.tmp / "x.txt", self.tmp / "o")
        bad = self.tmp / "bad.mp4"
        bad.write_bytes(b"x" * 100)
        with self.assertRaises(ValueError):
            dm.extract_frames(bad, self.tmp / "o")

    def test_group_key(self):
        self.assertEqual(dm.group_key("flight1__f000123.jpg"), "flight1")
        self.assertEqual(dm.group_key("photo.jpg"), "photo")

    def test_split_keeps_recordings_together_and_is_deterministic(self):
        files = [f"v{v}__f{i:06d}.jpg" for v in range(10) for i in range(10)]
        s1 = dm.split_by_group(files, (0.7, 0.2, 0.1), seed=1)
        s2 = dm.split_by_group(files, (0.7, 0.2, 0.1), seed=1)
        self.assertEqual(s1, s2)
        owner = {}
        for split, items in s1.items():
            for f in items:
                owner.setdefault(dm.group_key(f), set()).add(split)
        self.assertTrue(all(len(v) == 1 for v in owner.values()), "a recording was split across sets")
        self.assertEqual(sum(len(v) for v in s1.values()), 100)
        self.assertEqual({k: len(v) for k, v in s1.items()}, {"train": 70, "val": 20, "test": 10})
        with self.assertRaises(ValueError):
            dm.split_by_group(files, (0.5, 0.2, 0.1))

    def test_apply_split_copies_images_and_labels(self):
        src = self.tmp / "src"
        for i in range(4):
            write_img(src / f"v{i}__f000001.jpg")
            write_lbl(src / f"v{i}__f000001.txt", "0 0.5 0.5 0.2 0.2")
        sp = dm.split_by_group(dm.list_images(src), (0.5, 0.5, 0.0))
        counts = dm.apply_split(sp, src, self.tmp / "ds")
        self.assertEqual(counts["train"] + counts["val"], 4)
        rep = dm.validate_dataset(self.tmp / "ds")
        self.assertEqual(rep.issues_count, 0)
        self.assertEqual(rep.leakage_groups, [])


if __name__ == "__main__":
    unittest.main()

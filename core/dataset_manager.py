"""Local dataset tools: validation, import, YAML creation, frame extraction, leakage-aware split.

Expected YOLO layout (created by this module):
    <dataset>/images/{train,val,test}/*.jpg
    <dataset>/labels/{train,val,test}/*.txt     (class cx cy w h, all normalised 0-1)
A flat layout (images + .txt next to each other) is also validated.
Class IDs: 0 Drone, 1 Bird, 2 Helicopter.
"""
from __future__ import annotations

import csv
import json
import random
import shutil
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import yaml

from config.settings import DEFAULT_CLASS_NAMES, SUPPORTED_IMAGE_EXTENSIONS, SUPPORTED_VIDEO_EXTENSIONS

SPLITS = ("train", "val", "test")


# --------------------------------------------------------------------------- validation
@dataclass
class DatasetReport:
    root: str
    image_count: int = 0
    label_count: int = 0
    total_boxes: int = 0
    images_per_split: Dict[str, int] = field(default_factory=dict)
    class_counts: Dict[str, int] = field(default_factory=dict)
    empty_label_files: int = 0                       # valid "background" images
    missing_labels: List[str] = field(default_factory=list)
    orphan_labels: List[str] = field(default_factory=list)
    invalid_class_ids: List[str] = field(default_factory=list)
    invalid_boxes: List[str] = field(default_factory=list)
    unreadable_images: List[str] = field(default_factory=list)
    leakage_groups: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def issues_count(self) -> int:
        return (len(self.missing_labels) + len(self.orphan_labels) + len(self.invalid_class_ids)
                + len(self.invalid_boxes) + len(self.unreadable_images))

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["issues_count"] = self.issues_count
        return d


def list_images(root: Path | str) -> List[Path]:
    root = Path(root)
    search = root / "images" if (root / "images").is_dir() else root
    return sorted(p for p in search.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS)


def _split_of(image: Path, root: Path) -> str:
    try:
        parts = image.relative_to(root / "images").parts
    except ValueError:
        return "unsplit"
    return parts[0] if len(parts) > 1 and parts[0] in SPLITS else "unsplit"


def label_path_for(image: Path, root: Path) -> Path:
    images_root = root / "images"
    if images_root.is_dir():
        try:
            rel = image.relative_to(images_root)
            return (root / "labels" / rel).with_suffix(".txt")
        except ValueError:
            pass
    return image.with_suffix(".txt")


def group_key(filename: str) -> str:
    """Recording/video ID of an image. Frames made by extract_frames are named
    '<video>__f000123.jpg' so the group is the part before '__f'. Any other image is its
    own group (we cannot know which recording it came from)."""
    stem = Path(filename).stem
    return stem.split("__f")[0] if "__f" in stem else stem


def validate_label_file(path: Path, valid_ids: Sequence[int]) -> Tuple[int, Dict[int, int], List[str], List[str]]:
    """Returns (box_count, class_counts, invalid_class_msgs, invalid_box_msgs) for one label file."""
    counts: Dict[int, int] = defaultdict(int)
    bad_cls: List[str] = []
    bad_box: List[str] = []
    boxes = 0
    for ln, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        loc = f"{path.name}:{ln}"
        if len(parts) != 5:
            bad_box.append(f"{loc} expected 5 values (class cx cy w h), found {len(parts)}")
            continue
        try:
            cid = int(float(parts[0]))
            cx, cy, w, h = (float(v) for v in parts[1:])
        except ValueError:
            bad_box.append(f"{loc} non-numeric value")
            continue
        if float(parts[0]) != cid or cid not in valid_ids:
            bad_cls.append(f"{loc} invalid class id '{parts[0]}' (allowed: {sorted(valid_ids)})")
            continue
        if not all(0.0 <= v <= 1.0 for v in (cx, cy, w, h)):
            bad_box.append(f"{loc} coordinates must be between 0 and 1")
            continue
        if w <= 0 or h <= 0:
            bad_box.append(f"{loc} box width/height must be > 0")
            continue
        if cx - w / 2 < -1e-6 or cy - h / 2 < -1e-6 or cx + w / 2 > 1 + 1e-6 or cy + h / 2 > 1 + 1e-6:
            bad_box.append(f"{loc} box extends outside the image")
            continue
        boxes += 1
        counts[cid] += 1
    return boxes, dict(counts), bad_cls, bad_box


def validate_dataset(root: Path | str, class_names: Optional[Dict[int, str]] = None,
                     check_images: bool = True) -> DatasetReport:
    root = Path(root)
    names = class_names or DEFAULT_CLASS_NAMES
    rep = DatasetReport(root=str(root))
    if not root.is_dir():
        rep.warnings.append(f"Dataset folder not found: {root}")
        return rep
    images = list_images(root)
    rep.image_count = len(images)
    per_split: Dict[str, int] = defaultdict(int)
    class_counts = {n: 0 for n in names.values()}
    seen_labels = set()
    groups_by_split: Dict[str, set] = defaultdict(set)
    for img in images:
        split = _split_of(img, root)
        per_split[split] += 1
        groups_by_split[split].add(group_key(img.name))
        if check_images and cv2.imread(str(img)) is None:
            rep.unreadable_images.append(str(img.relative_to(root)))
        lbl = label_path_for(img, root)
        if not lbl.is_file():
            rep.missing_labels.append(str(img.relative_to(root)))
            continue
        seen_labels.add(lbl.resolve())
        rep.label_count += 1
        boxes, counts, bad_cls, bad_box = validate_label_file(lbl, list(names))
        rep.total_boxes += boxes
        rep.invalid_class_ids += bad_cls
        rep.invalid_boxes += bad_box
        if lbl.stat().st_size == 0:
            rep.empty_label_files += 1
        for cid, n in counts.items():
            class_counts[names[cid]] += n
    labels_root = root / "labels"
    if labels_root.is_dir():
        for lbl in labels_root.rglob("*.txt"):
            if lbl.resolve() not in seen_labels:
                rep.orphan_labels.append(str(lbl.relative_to(root)))
    rep.images_per_split = dict(per_split)
    rep.class_counts = class_counts
    # leakage: a recording that appears in more than one split
    splits = [s for s in per_split if s != "unsplit"]
    for i, a in enumerate(splits):
        for b in splits[i + 1:]:
            rep.leakage_groups += sorted(f"{g} ({a}/{b})" for g in groups_by_split[a] & groups_by_split[b])
    if not images:
        rep.warnings.append("No images found.")
    for cname, n in class_counts.items():
        if images and n == 0:
            rep.warnings.append(f"No labelled examples of class '{cname}'. The dataset cannot train that class.")
    if rep.leakage_groups:
        rep.warnings.append("Frames from the same recording appear in different splits (data leakage). "
                            "Re-split by recording with scripts/split_dataset.py.")
    rep.warnings.append("Licensing and label quality cannot be checked automatically; verify them yourself.")
    return rep


def save_report(report: DatasetReport, out_dir: Path | str, name: str = "dataset_report") -> Tuple[Path, Path]:
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    jp, cp = out_dir / f"{name}.json", out_dir / f"{name}.csv"
    jp.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    with open(cp, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "value"])
        w.writerow(["images", report.image_count]); w.writerow(["label_files", report.label_count])
        w.writerow(["total_boxes", report.total_boxes]); w.writerow(["issues", report.issues_count])
        for k, v in report.class_counts.items():
            w.writerow([f"class_{k}", v])
        for k, v in report.images_per_split.items():
            w.writerow([f"images_{k}", v])
    return jp, cp


# --------------------------------------------------------------------------- YAML
def create_dataset_yaml(dataset_root: Path | str, out_path: Path | str,
                        class_names: Optional[Dict[int, str]] = None) -> Path:
    root = Path(dataset_root).resolve()
    names = class_names or DEFAULT_CLASS_NAMES
    data: Dict[str, Any] = {"path": str(root), "train": "images/train", "val": "images/val"}
    if (root / "images" / "test").is_dir():
        data["test"] = "images/test"
    data["names"] = {int(k): v for k, v in sorted(names.items())}
    out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("# Generated by EYES OF THE DEVIL (local file)\n" +
                        yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return out_path


# --------------------------------------------------------------------------- import
def import_local_files(src_images: Path | str, dataset_root: Path | str, split: str = "train",
                       src_labels: Optional[Path | str] = None) -> Dict[str, int]:
    """Copy local images (+ YOLO .txt labels with the same name) into dataset/images|labels/<split>."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    src_images, dataset_root = Path(src_images), Path(dataset_root)
    if not src_images.is_dir():
        raise FileNotFoundError(f"Image folder not found: {src_images}")
    src_labels = Path(src_labels) if src_labels else src_images
    img_dir, lbl_dir = dataset_root / "images" / split, dataset_root / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True); lbl_dir.mkdir(parents=True, exist_ok=True)
    n_img = n_lbl = skipped = 0
    for img in sorted(src_images.iterdir()):
        if not img.is_file() or img.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            continue
        if (img_dir / img.name).exists():
            skipped += 1
            continue
        shutil.copy2(img, img_dir / img.name); n_img += 1
        lbl = src_labels / (img.stem + ".txt")
        if lbl.is_file():
            shutil.copy2(lbl, lbl_dir / lbl.name); n_lbl += 1
    return {"images_copied": n_img, "labels_copied": n_lbl, "skipped_existing": skipped}


# --------------------------------------------------------------------------- frame extraction
def extract_frames(video_path: Path | str, out_dir: Path | str, every_n: int = 30, max_frames: int = 0,
                   jpg_quality: int = 95) -> Dict[str, Any]:
    """Save every Nth frame as '<video>__fNNNNNN.jpg' and record source metadata in frames_index.csv."""
    video_path, out_dir = Path(video_path), Path(out_dir)
    if video_path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported video type: {video_path.suffix}")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Could not open video: {video_path}")
    out_dir.mkdir(parents=True, exist_ok=True)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    index_path = out_dir / "frames_index.csv"
    new_file = not index_path.exists()
    idx = saved = read = 0
    try:
        with open(index_path, "a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if new_file:
                w.writerow(["image", "source_video", "frame_index", "timestamp_s", "fps"])
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                read += 1
                if idx % max(1, every_n) == 0:
                    name = f"{video_path.stem}__f{idx:06d}.jpg"
                    cv2.imwrite(str(out_dir / name), frame, [cv2.IMWRITE_JPEG_QUALITY, int(jpg_quality)])
                    w.writerow([name, video_path.name, idx, f"{idx / fps:.3f}" if fps else "", f"{fps:.3f}"])
                    saved += 1
                    if max_frames and saved >= max_frames:
                        break
                idx += 1
    finally:
        cap.release()
    return {"video": video_path.name, "frames_read": read, "frames_saved": saved,
            "output_dir": str(out_dir), "index_file": str(index_path)}


# --------------------------------------------------------------------------- split by recording
def split_by_group(image_paths: Sequence[Path | str], ratios: Tuple[float, float, float] = (0.7, 0.2, 0.1),
                   seed: int = 42) -> Dict[str, List[str]]:
    """Assign whole recordings (groups) to train/val/test so that frames of one video never end up
    in two splits. Deterministic for a given seed."""
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("ratios must sum to 1.0")
    groups: Dict[str, List[str]] = defaultdict(list)
    for p in image_paths:
        groups[group_key(Path(p).name)].append(str(p))
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    total = sum(len(v) for v in groups.values())
    targets = dict(zip(SPLITS, (r * total for r in ratios)))
    result: Dict[str, List[str]] = {s: [] for s in SPLITS}
    for k in sorted(keys, key=lambda g: -len(groups[g])):           # big groups first
        # place in the split that is furthest below its target (ratio 0 splits are skipped)
        split = max((s for s in SPLITS if targets[s] > 0), key=lambda s: targets[s] - len(result[s]))
        result[split] += groups[k]
    return result


def apply_split(assignments: Dict[str, List[str]], src_labels: Optional[Path | str],
                dataset_root: Path | str, move: bool = False) -> Dict[str, int]:
    dataset_root = Path(dataset_root)
    op = shutil.move if move else shutil.copy2
    counts = {}
    for split, files in assignments.items():
        (dataset_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (dataset_root / "labels" / split).mkdir(parents=True, exist_ok=True)
        written = 0
        for f in files:
            f = Path(f)
            dest = dataset_root / "images" / split / f.name
            if dest.exists():
                # Two source folders can hold the same basename. Both shutil.copy2 and
                # shutil.move overwrite silently, so with move=True the first image was
                # destroyed and its label left paired with the second one.
                continue
            op(str(f), str(dest))
            written += 1
            lbl = (Path(src_labels) if src_labels else f.parent) / (f.stem + ".txt")
            if lbl.is_file():
                op(str(lbl), str(dataset_root / "labels" / split / lbl.name))
        counts[split] = written      # report what actually landed, not what was offered
    return counts


# --------------------------------------------------------------------------- convert downloaded datasets
DEFAULT_ALIASES = {"drone": 0, "drones": 0, "uav": 0, "uas": 0, "quadcopter": 0, "multirotor": 0,
                   "bird": 1, "birds": 1, "helicopter": 2, "heli": 2, "helicopters": 2, "chopper": 2}
SPLIT_DIR_ALIASES = {"train": "train", "valid": "val", "val": "val", "validation": "val", "test": "test"}


def load_source_names(yaml_path: Path | str) -> Dict[int, str]:
    """Read class names from a downloaded dataset's data.yaml (list or dict form)."""
    data = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8")) or {}
    names = data.get("names", {})
    if isinstance(names, list):
        return {i: str(n) for i, n in enumerate(names)}
    return {int(k): str(v) for k, v in names.items()}


def build_class_map(source_names: Dict[int, str], extra_map: Optional[Dict[str, str]] = None,
                    class_names: Optional[Dict[int, str]] = None) -> Dict[int, int]:
    """source class id -> our class id. Names match case-insensitively (see DEFAULT_ALIASES);
    extra_map entries like {'plane': 'none', '3': 'Helicopter'} override (value 'none' = ignore)."""
    ours = {v.lower(): k for k, v in (class_names or DEFAULT_CLASS_NAMES).items()}
    extra = {str(k).strip().lower(): str(v).strip().lower() for k, v in (extra_map or {}).items()}
    mapping: Dict[int, int] = {}
    for sid, name in source_names.items():
        key = name.strip().lower()
        target = extra.get(key, extra.get(str(sid)))
        if target is not None:
            if target in ours:
                mapping[sid] = ours[target]
            continue                                   # 'none' or unknown target -> unmapped
        if key in ours:
            mapping[sid] = ours[key]
        elif key in DEFAULT_ALIASES:
            mapping[sid] = DEFAULT_ALIASES[key]
    return mapping


def _convert_label_line(line: str, mapping: Dict[int, int]):
    """Returns ('ok', 'cls cx cy w h'), ('unmapped', src_id) or ('bad', None). Polygons become boxes."""
    parts = line.split()
    if len(parts) < 5:
        return "bad", None
    try:
        sid = int(float(parts[0]))
        vals = [float(v) for v in parts[1:]]
    except ValueError:
        return "bad", None
    if sid not in mapping:
        return "unmapped", sid
    if len(vals) == 4:
        cx, cy, w, h = vals
    elif len(vals) >= 6 and len(vals) % 2 == 0:       # segmentation polygon -> bounding box
        xs, ys = vals[0::2], vals[1::2]
        x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
        cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
    else:
        return "bad", None
    x1, y1, x2, y2 = max(0.0, cx - w / 2), max(0.0, cy - h / 2), min(1.0, cx + w / 2), min(1.0, cy + h / 2)
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        return "bad", None
    return "ok", f"{mapping[sid]} {(x1 + w / 2):.6f} {(y1 + h / 2):.6f} {w:.6f} {h:.6f}"


def remap_dataset(source_root: Path | str, dest_root: Path | str, tag: str,
                  extra_map: Optional[Dict[str, str]] = None, unmapped: str = "skip-image",
                  class_names: Optional[Dict[int, str]] = None) -> Dict[str, Any]:
    """Convert a downloaded YOLO/Roboflow dataset to this project's classes and folder layout.

    unmapped='skip-image' (default): images containing a class we do not use (e.g. airplane) are
    skipped entirely, so un-boxed planes never teach the model that planes are background.
    unmapped='drop-box': only that box is removed (riskier).
    The dataset's own train/valid/test split is kept. Files are renamed '<tag>--<original>'.
    """
    if unmapped not in ("skip-image", "drop-box"):
        raise ValueError("unmapped must be 'skip-image' or 'drop-box'")
    source_root, dest_root = Path(source_root), Path(dest_root)
    yml = next((p for p in (source_root / "data.yaml", source_root / "data.yml") if p.is_file()), None)
    if yml is None:
        raise FileNotFoundError(f"data.yaml not found in {source_root}")
    src_names = load_source_names(yml)
    mapping = build_class_map(src_names, extra_map, class_names)
    if not mapping:
        raise ValueError(f"No source class could be matched to Drone/Bird/Helicopter. Source classes: {src_names}. "
                         "Use extra_map (CLI: --map \"name=Drone\").")
    names = class_names or DEFAULT_CLASS_NAMES
    result: Dict[str, Any] = {"source_classes": src_names,
                              "mapping": {src_names[s]: names[d] for s, d in mapping.items()},
                              "unmapped_source_classes": [n for s, n in src_names.items() if s not in mapping],
                              "images_copied": 0, "images_skipped_unmapped": 0, "images_skipped_no_label": 0,
                              "bad_label_lines": 0, "dropped_boxes": 0, "per_split": {},
                              "boxes_per_class": {n: 0 for n in names.values()}}
    for dir_name, split in SPLIT_DIR_ALIASES.items():
        for img_dir, lbl_dir in ((source_root / dir_name / "images", source_root / dir_name / "labels"),
                                 (source_root / "images" / dir_name, source_root / "labels" / dir_name)):
            if not img_dir.is_dir():
                continue
            for img in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS):
                lbl = lbl_dir / (img.stem + ".txt")
                if not lbl.is_file():
                    result["images_skipped_no_label"] += 1
                    continue
                out_lines, skip = [], False
                for line in lbl.read_text(encoding="utf-8", errors="replace").splitlines():
                    if not line.strip():
                        continue
                    kind, val = _convert_label_line(line, mapping)
                    if kind == "ok":
                        out_lines.append(val)
                    elif kind == "unmapped":
                        if unmapped == "skip-image":
                            skip = True
                            break
                        result["dropped_boxes"] += 1
                    else:
                        result["bad_label_lines"] += 1
                if skip:
                    result["images_skipped_unmapped"] += 1
                    continue
                new_name = f"{tag}--{img.stem}"
                (dest_root / "images" / split).mkdir(parents=True, exist_ok=True)
                (dest_root / "labels" / split).mkdir(parents=True, exist_ok=True)
                shutil.copy2(img, dest_root / "images" / split / (new_name + img.suffix.lower()))
                (dest_root / "labels" / split / (new_name + ".txt")).write_text(
                    "\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")
                result["images_copied"] += 1
                result["per_split"][split] = result["per_split"].get(split, 0) + 1
                for ln in out_lines:
                    result["boxes_per_class"][names[int(ln.split()[0])]] += 1
    return result

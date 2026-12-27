"""Central configuration: paths, class mapping and user settings.

Everything here is local. Settings are stored in the local SQLite database
(table `settings`), never in the cloud.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:  # PyYAML is installed together with Ultralytics.
    import yaml
except ImportError:  # pragma: no cover - fallback keeps the app importable
    yaml = None

APP_NAME = "EYES OF THE DEVIL"
APP_FULL_NAME = "EYES OF THE DEVIL \u2013 AI Aerial Object Detection and Tracking System"
RESEARCH_TITLE = ("AI-Based Aerial Object Detection and Tracking Using Recorded "
                  "and Live Video for Border Surveillance")
INSTITUTION = "Oriental College of Technology, Bhopal, Madhya Pradesh, India"
DEPARTMENT = "Data Science"
GUIDE = "Prof. Umesh Joshi"
ACADEMIC_YEAR = "2026\u20132027"
TEAM = ["Yash Basediya", "Samarth Gokhe", "Akilesh Choudhar", "Kartik Wankhede"]
DISCLAIMER = "AI-generated detections are predictions and require human verification."

# Fixed class mapping (also stored in config/classes.yaml).
DEFAULT_CLASS_NAMES: Dict[int, str] = {0: "Drone", 1: "Bird", 2: "Helicopter"}
DEFAULT_CLASS_COLORS: Dict[int, Tuple[int, int, int]] = {
    0: (60, 76, 231), 1: (113, 204, 46), 2: (0, 165, 255)}

SUPPORTED_VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")
SUPPORTED_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


def get_project_root() -> Path:
    """Project root. Can be overridden with the EOTD_ROOT environment variable."""
    env = os.environ.get("EOTD_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return Path(__file__).resolve().parent.parent


@dataclass
class ProjectPaths:
    root: Path
    # Mirrors AppSettings.output_dir. An absolute path is used as given; anything else is
    # taken relative to the project root, so the default "outputs" keeps working.
    output_dir: str = "outputs"

    @property
    def config_dir(self) -> Path: return self.root / "config"
    @property
    def models_dir(self) -> Path: return self.root / "models"
    @property
    def data_dir(self) -> Path: return self.root / "data"
    @property
    def raw_dir(self) -> Path: return self.data_dir / "raw"
    @property
    def frames_dir(self) -> Path: return self.data_dir / "extracted_frames"
    @property
    def annotated_dir(self) -> Path: return self.data_dir / "annotated"
    @property
    def processed_dir(self) -> Path: return self.data_dir / "processed"
    @property
    def dataset_dir(self) -> Path: return self.data_dir / "dataset"
    @property
    def tmp_dir(self) -> Path: return self.data_dir / "tmp"
    @property
    def outputs_dir(self) -> Path:
        p = Path((self.output_dir or "outputs").strip()).expanduser()
        return p if p.is_absolute() else self.root / p
    @property
    def videos_dir(self) -> Path: return self.outputs_dir / "videos"
    @property
    def reports_dir(self) -> Path: return self.outputs_dir / "reports"
    @property
    def exports_dir(self) -> Path: return self.outputs_dir / "exports"
    @property
    def logs_dir(self) -> Path: return self.outputs_dir / "logs"
    @property
    def training_dir(self) -> Path: return self.outputs_dir / "training"
    @property
    def db_path(self) -> Path: return self.data_dir / "eyes_of_the_devil.db"
    @property
    def classes_yaml(self) -> Path: return self.config_dir / "classes.yaml"
    @property
    def tracker_yaml(self) -> Path: return self.config_dir / "bytetrack.yaml"
    @property
    def dataset_yaml(self) -> Path: return self.root / "training" / "dataset.yaml"

    def ensure(self) -> None:
        for p in (self.models_dir, self.raw_dir, self.frames_dir, self.annotated_dir,
                  self.processed_dir, self.dataset_dir, self.tmp_dir, self.videos_dir,
                  self.reports_dir, self.exports_dir, self.logs_dir, self.training_dir):
            p.mkdir(parents=True, exist_ok=True)


def load_classes(classes_yaml: Optional[Path] = None) -> Tuple[Dict[int, str], Dict[int, Tuple[int, int, int]]]:
    """Read class names and colours from config/classes.yaml (falls back to built-ins)."""
    path = Path(classes_yaml) if classes_yaml else get_project_root() / "config" / "classes.yaml"
    if yaml is None or not path.exists():
        return dict(DEFAULT_CLASS_NAMES), dict(DEFAULT_CLASS_COLORS)
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    names = {int(k): str(v) for k, v in (data.get("names") or {}).items()}
    colors = {int(k): tuple(int(c) for c in v) for k, v in (data.get("colors") or {}).items()}
    if not names:
        names = dict(DEFAULT_CLASS_NAMES)
    for cid in names:
        colors.setdefault(cid, DEFAULT_CLASS_COLORS.get(cid, (200, 200, 200)))
    return names, colors


@dataclass
class AppSettings:
    model_path: str = "models/best.pt"
    auto_load_model: bool = True
    # Measured on the drone/bird/helicopter test clips (24 Nov 2026): running the detector at
    # 1280 instead of 640 raises recall on every class (drone 94%->99%, bird 66%->86%,
    # helicopter 68%->76%) because aerial objects are only a few pixels wide in 640-wide video.
    # At 1280 the detections are also more confident, so conf 0.45 removes false alarms without
    # losing real objects. Do not raise conf above 0.45 at imgsz 640: there it only loses detections.
    conf_threshold: float = 0.45
    iou_threshold: float = 0.50
    device: str = "auto"                 # auto | cpu | cuda:0 ...
    imgsz: int = 1280
    camera_index: int = 0
    process_width: int = 0               # 0 = keep original width
    frame_skip: int = 1                  # 1 = process every frame
    smooth_window: int = 0               # 0 = off; N = majority-vote class label over last N frames per track
    max_frames: int = 0                  # 0 = unlimited
    selected_classes: List[int] = field(default_factory=lambda: [0, 1, 2])
    tracker_type: str = "bytetrack"      # bytetrack | iou_fallback
    export_annotated_video: bool = True
    video_codec: str = "mp4v"
    log_frame_metrics: bool = True
    output_dir: str = "outputs"
    retention_days: int = 0              # 0 = keep forever
    offline_mode: bool = True
    enforce_network_guard: bool = True

    def validate(self) -> List[str]:
        """Clamp values into valid ranges; return a list of human-readable corrections."""
        notes: List[str] = []

        def clamp(name: str, lo, hi):
            v = getattr(self, name)
            nv = min(max(v, lo), hi)
            if nv != v:
                notes.append(f"{name} must be between {lo} and {hi}; changed {v} -> {nv}.")
                setattr(self, name, nv)

        clamp("conf_threshold", 0.01, 0.99)
        clamp("iou_threshold", 0.05, 0.95)
        clamp("imgsz", 160, 2048)
        clamp("camera_index", 0, 20)
        clamp("process_width", 0, 7680)
        clamp("frame_skip", 1, 120)
        clamp("max_frames", 0, 10_000_000)
        clamp("smooth_window", 0, 300)
        clamp("retention_days", 0, 3650)
        if self.tracker_type not in ("bytetrack", "iou_fallback"):
            notes.append(f"tracker_type '{self.tracker_type}' unknown; using 'bytetrack'.")
            self.tracker_type = "bytetrack"
        valid = set(DEFAULT_CLASS_NAMES)
        cleaned = sorted({int(c) for c in self.selected_classes if int(c) in valid})
        # Compare against validity, not against the cleaned list: cleaned is sorted and
        # de-duplicated, so [2, 0] used to report "invalid IDs" when nothing was invalid.
        if any(int(c) not in valid for c in self.selected_classes):
            notes.append("selected_classes contained invalid IDs; they were removed.")
        self.selected_classes = cleaned
        return notes

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AppSettings":
        known = {f.name for f in fields(cls)}
        obj = cls(**{k: v for k, v in data.items() if k in known})
        obj.validate()
        return obj

    def resolve_path(self, root: Path, value: Optional[str] = None) -> Path:
        p = Path(value if value is not None else self.model_path).expanduser()
        return p if p.is_absolute() else Path(root) / p


def load_settings(db) -> AppSettings:
    """Load settings from the SQLite `settings` table; defaults fill missing keys."""
    stored: Dict[str, Any] = {}
    for key, raw in db.get_all_settings().items():
        try:
            stored[key] = json.loads(raw)
        except (TypeError, ValueError):
            continue
    return AppSettings.from_dict(stored)


def save_settings(db, settings: AppSettings) -> List[str]:
    notes = settings.validate()
    for key, value in settings.to_dict().items():
        db.set_setting(key, json.dumps(value))
    return notes

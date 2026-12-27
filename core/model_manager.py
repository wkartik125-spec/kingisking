"""Model management: locate, validate, load and unload the local custom model."""
from __future__ import annotations

import gc
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from config.settings import DEFAULT_CLASS_NAMES
from core.detector import Detector, YoloBackend, validate_class_names

# Status values shown in the UI
NOT_FOUND = "not_found"
UNLOADED = "unloaded"
LOADED = "loaded"
INVALID_CLASSES = "invalid_classes"
ERROR = "error"

MISSING_MODEL_TITLE = "Custom three-class model not found"


@dataclass
class LoadResult:
    ok: bool
    status: str
    message: str


def available_devices() -> List[str]:
    """['auto', 'cpu'] plus any CUDA GPUs PyTorch can see (empty extras if torch is absent)."""
    devices = ["auto", "cpu"]
    try:
        import torch  # type: ignore
        if torch.cuda.is_available():
            devices += [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    except Exception:
        pass
    return devices


def resolve_device(choice: str) -> str:
    if choice != "auto":
        return choice
    devs = available_devices()
    return next((d for d in devs if d.startswith("cuda")), "cpu")


class ModelManager:
    def __init__(self, project_root: Path, detector: Detector, db=None):
        self.root = Path(project_root)
        self.detector = detector
        self.db = db
        self.status = UNLOADED
        self.message = "No model loaded yet."
        self.model_path: Optional[Path] = None
        self.device = "cpu"
        self.class_names: dict = {}

    # ---- queries --------------------------------------------------------
    def weights_exist(self, model_path: str | Path) -> bool:
        return self._abs(model_path).is_file()

    def _abs(self, model_path: str | Path) -> Path:
        p = Path(model_path).expanduser()
        return p if p.is_absolute() else self.root / p

    @property
    def is_ready(self) -> bool:
        return self.status == LOADED and self.detector.is_loaded

    def missing_model_help(self, model_path: str | Path = "models/best.pt") -> str:
        return (f"{MISSING_MODEL_TITLE}. Place your trained YOLO weights at "
                f"'{self._abs(model_path)}' (see models/README.md), then press 'Load model'. "
                "Detection stays disabled until a valid Drone/Bird/Helicopter model is loaded.")

    # ---- actions ----------------------------------------------------------
    def load(self, model_path: str | Path, device_choice: str = "auto") -> LoadResult:
        path = self._abs(model_path)
        self.unload(quiet=True)
        self.model_path = path
        if not path.is_file():
            return self._set(False, NOT_FOUND, self.missing_model_help(model_path))
        if path.suffix.lower() != ".pt":
            return self._set(False, ERROR, f"Expected a .pt file but got '{path.suffix}'.")
        device = resolve_device(device_choice)
        try:
            with self.detector.lock:     # never swap weights under a running forward pass
                names = self.detector.backend.load(path, device)
        except Exception as exc:  # noqa: BLE001 - show a friendly message instead of a traceback
            return self._set(False, ERROR, f"Could not load the model: {exc}")
        self.class_names = dict(names)
        ok, msg = validate_class_names(names)
        self.device = device
        if not ok:
            with self.detector.lock:
                self.detector.backend.unload()
            self.detector.mark_loaded(False)
            return self._set(False, INVALID_CLASSES, msg)
        self.detector.class_names = dict(DEFAULT_CLASS_NAMES)
        self.detector.mark_loaded(True)
        return self._set(True, LOADED, f"Model loaded on {device}. {msg}")

    def unload(self, quiet: bool = False) -> None:
        self.detector.mark_loaded(False)
        try:
            with self.detector.lock:     # torch.cuda.empty_cache() under a live predictor crashes
                self.detector.backend.unload()
        except Exception:
            pass
        gc.collect()
        if not quiet:
            self.status, self.message, self.class_names = UNLOADED, "Model unloaded.", {}

    def reload(self, device_choice: str = "auto") -> LoadResult:
        if self.model_path is None:
            return LoadResult(False, UNLOADED, "No model path to reload.")
        return self.load(self.model_path, device_choice)

    def _set(self, ok: bool, status: str, message: str) -> LoadResult:
        self.status, self.message = status, message
        if self.db is not None:
            try:
                self.db.execute(
                    "INSERT INTO model_records(model_path, loaded_at, device, class_names_json, valid, message) "
                    "VALUES(?,?,?,?,?,?)",
                    (str(self.model_path), datetime.now().isoformat(timespec="seconds"), self.device,
                     json.dumps({str(k): v for k, v in self.class_names.items()}), int(ok), message))
            except Exception:
                pass
        return LoadResult(ok, status, message)

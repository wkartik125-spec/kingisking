"""Builds the shared, long-lived objects (database, detector, model manager, ...).

No Streamlit import here: the UI wraps `build_services()` in st.cache_resource.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from config.settings import (AppSettings, ProjectPaths, get_project_root, load_classes, load_settings,
                             save_settings)
from core import offline_guard
from core.camera_processor import CameraWorker
from core.detector import Detector
from core.event_logger import EventLogger
from core.model_manager import ModelManager
from core.video_processor import VideoProcessor
from database.database import Database
from utils.file_utils import cleanup_old_files


@dataclass
class Services:
    paths: ProjectPaths
    db: Database
    settings: AppSettings
    logger: EventLogger
    detector: Detector
    model_manager: ModelManager
    video_processor: VideoProcessor
    camera: CameraWorker
    class_names: dict
    class_colors: dict

    def update_settings(self, new_settings: AppSettings) -> list:
        notes = save_settings(self.db, new_settings)
        previous_output_dir = self.settings.output_dir
        self.settings = new_settings
        if (new_settings.output_dir or "outputs") != (previous_output_dir or "outputs"):
            # Apply it now rather than only on restart; the processor caches videos_dir.
            was = self.paths.output_dir
            self.paths.output_dir = new_settings.output_dir or "outputs"
            try:
                self.paths.ensure()
                self.video_processor.output_dir = self.paths.videos_dir
            except OSError as exc:
                self.paths.output_dir = was
                notes.append(f"Output folder '{new_settings.output_dir}' could not be created "
                             f"({exc}); keeping '{was}'.")
        if new_settings.tracker_type != self.detector.tracker_type:
            # A new tracker numbers from 1 again, so clear the old state instead of
            # mixing two id spaces inside one session's events.
            self.detector.tracker_type = new_settings.tracker_type
            self.detector.reset_tracker()
        self.apply_offline_policy()
        return notes

    def apply_offline_policy(self) -> None:
        if self.settings.offline_mode and self.settings.enforce_network_guard:
            offline_guard.enable()
        else:
            offline_guard.disable()


def build_services(root: Optional[Path] = None, auto_load: bool = True, backend: Any = None) -> Services:
    root = Path(root) if root else get_project_root()
    paths = ProjectPaths(root)
    paths.ensure()
    db = Database(paths.db_path)
    settings = load_settings(db)
    if settings.output_dir and settings.output_dir != paths.output_dir:
        paths.output_dir = settings.output_dir      # the saved setting used to be ignored
        paths.ensure()
    names, colors = load_classes(paths.classes_yaml)
    logger = EventLogger(db)
    detector = Detector(backend=backend, class_names=names, tracker_type=settings.tracker_type,
                        tracker_config=str(paths.tracker_yaml))
    manager = ModelManager(root, detector, db)
    services = Services(paths, db, settings, logger, detector, manager,
                        VideoProcessor(detector, logger, colors, paths.videos_dir),
                        CameraWorker(detector, logger, colors), names, colors)
    services.apply_offline_policy()
    if settings.retention_days:
        logger.prune_older_than(settings.retention_days)
    cleanup_old_files(paths.tmp_dir, 1)
    if auto_load and settings.auto_load_model and manager.weights_exist(settings.model_path):
        manager.load(settings.model_path, settings.device)
    elif not manager.weights_exist(settings.model_path):
        manager.status, manager.message = "not_found", manager.missing_model_help(settings.model_path)
    return services

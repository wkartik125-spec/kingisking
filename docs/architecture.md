# Architecture

## Layers
| Layer | Files | Responsibility |
|---|---|---|
| UI | `app.py`, `pages/*.py`, `utils/ui.py` | Streamlit navigation, forms, charts. Contains no model logic. |
| Services | `core/services.py` | Builds one shared set of objects (DB, detector, model manager, processors). Cached with `st.cache_resource`. |
| Detection | `core/detector.py`, `core/model_manager.py`, `core/tracker.py` | Wraps Ultralytics YOLO (`YoloBackend`), validates class names, ByteTrack through `model.track(persist=True)`, simple IoU fallback tracker. |
| Pipelines | `core/video_processor.py`, `core/camera_processor.py` | Read frames (OpenCV), detect, draw, log, export. Run in background threads so the UI stays responsive. |
| Data | `database/`, `core/event_logger.py`, `core/analytics.py`, `core/dataset_manager.py` | SQLite storage, queries/export, Pandas analytics, dataset tools. |
| Safety | `core/offline_guard.py`, `core/offline_verify.py` | Blocks non-local network access; static + runtime offline verification. |
| Training | `training/train.py`, `training/evaluate.py` | Command-line training/evaluation with local files only. |

## Data flow (recorded video)
`upload → utils.video_utils (validate + metadata) → VideoProcessor.run → [per frame] resize → Detector.detect → draw_detections →
VideoWriter + EventLogger.log_frame → VideoJob.snapshot() → fragment refresh in the page`.

## Tracking
ByteTrack runs inside Ultralytics (`config/bytetrack.yaml`). Tracker state persists between frames (`persist=True`) and is reset exactly
once per new session (`Detector.reset_tracker`). A lost object that reappears may get a new ID; the app never claims continuity.
`iou_fallback` (Settings) is a small greedy IoU tracker used for tests/backup – it is **not** ByteTrack.

## Database (SQLite, local file `data/eyes_of_the_devil.db`)
`settings`, `sessions`, `events`, `frame_metrics`, `dataset_reports`, `model_records` (see `database/schema.sql`).
A short-lived connection per operation makes it safe for worker threads. Deleting a session cascades to its events.

## Threading model
* `VideoJob` – one thread per processing run, stoppable with an `Event`; releases capture/writer in `finally`.
* `CameraWorker` – one capture+inference thread; consecutive read failures ⇒ `disconnected`; always releases the camera.
* `Detector` serialises model calls with a lock.

## Class mapping (fixed)
`{0: Drone, 1: Bird, 2: Helicopter}` – `config/classes.yaml`. A model that differs is rejected by `validate_class_names`.

## Out of scope by design
Radar, weapon targeting, interception, autonomous engagement, cloud services, accounts/authentication.

# EYES OF THE DEVIL – AI Aerial Object Detection and Tracking System

**Research title:** AI-Based Aerial Object Detection and Tracking Using Recorded and Live Video for Border Surveillance
**Institution:** Oriental College of Technology, Bhopal, Madhya Pradesh, India · **Department:** Data Science
**Project guide:** Prof. Umesh Joshi · **Academic year:** 2026–2027

> ⚠️ **AI-generated detections are predictions and require human verification.**
> This is a defensive, human-reviewed visual-monitoring prototype. It has no radar integration, weapon targeting,
> interception or autonomous response, and it must never be extended with them.

---

## 1. Project overview
A local, offline Streamlit application that runs a custom YOLO model on **recorded video** and a **local webcam**, tracks
objects with **ByteTrack**, stores every detection in **SQLite**, and shows analytics, dataset tools, training and evaluation.
Target classes: `0 Drone`, `1 Bird`, `2 Helicopter`.

**Honest status:** the application code is complete. **No trained three-class model ships with it**, and no accuracy, mAP, FPS or
latency number exists until *you* train a model and measure it. Until `models/best.pt` is present the app opens normally,
shows *"Custom three-class model not found"*, and disables detection (nothing is faked).

## 2. Research objectives
1. Detect and classify Drone / Bird / Helicopter in video.
2. Keep object IDs across frames (multi-object tracking).
3. Work on recorded files and live camera input, fully offline.
4. Log events locally and report real analytics.
5. Provide dataset, training and evaluation tooling so results are reproducible.

## 3. Features
Home dashboard · Recorded video detection (upload, thresholds, class filter, frame skip, resolution, stop, annotated-video export) ·
Live webcam detection (background thread, camera index, FPS/latency, no recording) · ByteTrack tracking + track analysis ·
Plotly analytics · Event logs (search, filters, CSV/JSON export, deletion) · Dataset manager (validate YOLO labels, import, YAML,
frame extraction, split by recording) · Model manager (load/reload/unload, class validation, CPU/GPU) · Training and evaluation
scripts · Settings, privacy tools, offline mode with a network guard · Automated tests · Offline verification report.

## 4. System architecture
```
Streamlit pages (pages/)  ──►  core/services.py  ──►  Detector (YOLO + ByteTrack)
        │                           │                  VideoProcessor / CameraWorker (threads)
        │                           ├──► EventLogger ──► SQLite (data/eyes_of_the_devil.db)
        │                           ├──► ModelManager, DatasetManager, Analytics
        └── utils/ (OpenCV drawing, charts, files)      offline_guard (blocks non-local network)
```
Details: `docs/architecture.md`.

## 5. Technologies
Python · OpenCV · Ultralytics YOLO · PyTorch · ByteTrack (local `config/bytetrack.yaml`) · Streamlit · Plotly · Pandas · NumPy ·
SQLite (`sqlite3`, built into Python) · Pytest.

## 6. Hardware requirements
* Minimum: 64-bit PC, 8 GB RAM, ~5 GB free disk. CPU inference works but is slow (a few FPS).
* Recommended: NVIDIA GPU (4 GB+ VRAM) for training and smoother live detection. Training on CPU is possible only for tiny tests.
* A webcam is needed only for live detection.

## 7. Python environment setup
Use Python 3.10, 3.11 or 3.12 (64-bit). Open a terminal in the project folder.

Windows (PowerShell):
```
python -m venv .venv
.venv\Scripts\activate
```
Linux / macOS:
```
python3 -m venv .venv
source .venv/bin/activate
```

## 8. Dependency installation (one-time internet needed)
```
python -m pip install --upgrade pip
pip install -r requirements.txt
```
GPU users: install the CUDA build of PyTorch first using the selector on the official PyTorch website, then run the command above.
Check: `python -c "import torch, ultralytics, streamlit, cv2; print('ok', torch.cuda.is_available())"`

## 9. Local model placement
Put your trained weights at **`models/best.pt`** (see `models/README.md`). Start the app, open **Model Management**, press **Load model**.
The model must have exactly the classes `{0: Drone, 1: Bird, 2: Helicopter}`; a general COCO model is rejected on purpose.

## 10. Dataset preparation
1. Collect videos/images you are *allowed* to use; check licences and labels yourself. Do not assume a dataset contains these classes.
2. Extract frames: `python scripts/extract_frames.py --video data/raw/clip.mp4 --every 30 --out data/extracted_frames`
3. Label the frames in YOLO format (`class cx cy w h`, normalised) with a **local** labelling tool; save `.txt` next to the images
   (put them in `data/annotated/`).
4. Split **by recording** (no frame leakage): `python scripts/split_dataset.py --source data/annotated --dataset data/dataset`
5. Validate: `python scripts/validate_dataset.py --dataset data/dataset --write-yaml`
   (reports go to `outputs/reports/`, YAML to `training/dataset.yaml`). Fix every reported issue.

## 11. Model training
Copy pretrained base weights to `models/base/` yourself (one-time download from a trusted source; the project never downloads).
```
python training/train.py --data training/dataset.yaml --weights models/base/yolo11n.pt --epochs 50 --imgsz 640 --batch 16 --lr0 0.01 --device auto
```
Settings above are **provisional starting points**, not results. Lower `--batch` if memory runs out. Resume an interrupted run with
`--resume outputs/training/<run>/weights/last.pt`. Results (weights, `results.csv`, plots) are written to `outputs/training/<run>/`.
Add `--copy-best-to-models` to install the new `best.pt` (the old one is backed up).

## 12. Model evaluation
```
python training/evaluate.py --weights models/best.pt --data training/dataset.yaml --split val
```
Writes `outputs/reports/evaluation_<time>.csv/.json` with precision, recall, F1, mAP@0.50, mAP@0.50:0.95, per-class metrics,
mean matched IoU and the confusion matrix. Tracking metrics (IDF1, HOTA, ID switches) are marked `not_computed` because no tracking
ground truth exists.

## 13. Recorded-video usage
Run the app (`streamlit run app.py`) → **Recorded Video Detection** → upload MP4/AVI/MOV/MKV (or type a local path) → set confidence,
classes, processing width, frame skip → **Start processing**. Frames, boxes, labels, confidences, track IDs, FPS and latency appear live.
**Stop** works at any time. Download the annotated video, CSV and JSON afterwards.

## 14. Live-camera usage
**Live Camera Detection** → choose camera index (0 = default) → **Start camera** → **Stop camera**. OpenCV reads the webcam locally in a
background thread; nothing is recorded or uploaded; the camera is released on stop or disconnect.

## 15. Analytics
**Detection Analytics** and **Object Tracking** use only stored detections: totals, per-class counts, unique track IDs, class
distribution, detections over time, confidence histogram, FPS, latency, track lifetimes and trajectories. No data → no charts.

## 16. Report export
* Per processing session: CSV + JSON + annotated video (download buttons; copies in `outputs/exports/` and `outputs/videos/`).
* **Detection Event Logs**: filtered CSV/JSON export.
* Dataset reports and evaluation reports: `outputs/reports/`.

## 17. Troubleshooting
| Problem | What to do |
|---|---|
| "Custom three-class model not found" | Put your weights at `models/best.pt`, then Model Management → Load model. |
| "Class mismatch … 80 classes" | You loaded a COCO model. Train/use a model with classes Drone, Bird, Helicopter. |
| `ModuleNotFoundError` | Activate the virtual environment, then `pip install -r requirements.txt`. |
| Camera does not open | Try another index (0,1,2), close Zoom/Teams/other apps, allow camera permission in the OS. |
| Very slow detection | Use a smaller *Processing width* (e.g. 640), raise *Frame skipping*, or use a GPU. |
| Annotated video will not play in the browser | Open the saved file with VLC; or choose codec `XVID`/`MJPG` in Settings. |
| "Offline mode blocked a network connection" | Expected: something tried to reach the internet. Remove that dependency, or switch the guard off in Settings only if you must. |
| CUDA out of memory (training) | Lower `--batch` and/or `--imgsz`. |
| Large upload fails | Type the video's local path instead of uploading. |

## 18. Offline operation
After installation nothing needs the internet. No API keys, cloud services, telemetry or automatic model downloads exist.
Safeguards: Ultralytics offline flags, telemetry off, localhost-only server, and a **network guard** that blocks every non-loopback
connection while Offline mode is on. Verify with `python scripts/offline_check.py` (report: `outputs/reports/offline_report.json`)
and `python -m pytest tests/test_offline.py`. Also try the app once with Wi-Fi switched off.

## 19. Project limitations
* No trained model is included; all detection quality depends on your data and training.
* Small, distant, blurred or low-contrast objects; birds that look like drones; glare and clutter cause errors.
* ByteTrack IDs can change after an object is lost; identity continuity is never guaranteed.
* Webcam FPS depends on hardware; the live camera and real YOLO inference were **not verified** by the author tool in its build
  environment (no webcam, GPU, PyTorch or Ultralytics there). See `docs/user_guide.md` for a first-run checklist.
* Authentication is intentionally omitted (single-user local prototype).

## 20. Team and institution
Yash Basediya · Samarth Gokhe · Akilesh Choudhar · Kartik Wankhede
Guide: Prof. Umesh Joshi — Oriental College of Technology, Bhopal, Madhya Pradesh, India — Department of Data Science, 2026–2027.

## Run the tests
```
python -m pytest tests -q          # or: python -m unittest discover -s tests -t .
```

# Verification report (what was actually run, and what was not)

Built and checked on 2026-11-22 in a sandbox: Linux, Python 3.12.3, 1 CPU core, 4 GB RAM, no GPU, no webcam, **no internet**.
Packages present: OpenCV, NumPy, Pandas, PyYAML, SciPy. Packages NOT present (could not be installed): Streamlit, Plotly, PyTorch,
Ultralytics, Pytest.

## A. Project status
All source files, docs, scripts, tests, SQLite schema and the Streamlit pages exist. No trained model, dataset or measured result exists.

## B. Tests actually executed
`python -m unittest discover -s tests -t .` → **91 tests, 89 passed, 2 skipped, 0 failed** (about 2.5 s).
Pytest itself was unavailable; the tests are `unittest` classes and are collected by pytest unchanged.

| Area | Result |
|---|---|
| Config, class mapping, settings round-trip in SQLite, path creation | passed |
| Model missing → clear message, detection disabled, no fake output | passed |
| Model class validation (exact mapping accepted; COCO-like, wrong order, missing class rejected) | passed |
| SQLite init, event logging, filters, CSV export, JSON export, cascade delete, retention | passed |
| Dataset validation (missing labels, bad class IDs, bad boxes, unreadable images, orphan labels, leakage), YAML, import, frame extraction, split by recording | passed |
| Invalid / corrupted / empty / unsupported video handling, metadata (real OpenCV-written videos) | passed |
| Video pipeline end-to-end: read → detect → track → log → annotated-video export; frame skip, max frames, resize, class filter, stop, tracker reset per session, thread job, file release | passed (using a **scripted stub backend**, see below) |
| Camera worker with a fake capture object: run, count, stop/release, disconnect, unopenable camera, no model, no recordings written | passed |
| Analytics numbers, track loss accounting, IoU / precision / recall / F1 / matching helpers | passed |
| Offline guard (blocks external connect + DNS, allows loopback, restores), static scan, requirements scan, config scan, full pipeline under the guard | passed |
| Streamlit page smoke tests (`streamlit.testing`) | **skipped – Streamlit not installed** |

Also run: every page and `app.py` were executed against a stand-in `streamlit`/`plotly` module (no model; model + seeded data; video job start/finish;
camera start/stop; model load) with **0 exceptions**. This checks Python logic only, not real Streamlit behaviour.
CLI tools `extract_frames`, `split_dataset`, `validate_dataset`, `offline_check` ran for real; `train.py` / `evaluate.py` fail cleanly with clear messages.

## C. Offline verification (`outputs/reports/offline_report.json`)
PASS: no network/cloud/API imports or URLs or key names in project code; no cloud packages in `requirements.txt`; telemetry off + localhost-only
server; runtime guard blocks outside connections. Limit: third-party internals were not audited and the network cable was not unplugged.

## D. Model status
No model was provided or loaded. Real YOLO inference is **unverified**. The stub backend in `tests/fixtures.py` is a labelled test fixture and is not used by the app.

## E. Camera status
The physical webcam was **not tested** (none available). Only the worker logic was tested with a fake capture.

## F. Not verified / needs your computer
Real Streamlit rendering and `streamlit run app.py` launch · real ByteTrack via Ultralytics · GPU use · model training and evaluation ·
H.264 export · browser playback of exported videos · the pinned-range compatibility of newest Streamlit/PyTorch/Ultralytics versions.

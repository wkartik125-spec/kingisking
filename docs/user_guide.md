# User guide

## First run checklist (do this once, in order)
1. `streamlit run app.py` → Home Dashboard opens. Model status says *not found* – that is correct.
2. Run `python -m pytest tests -q` → all pass (2 page tests run only when Streamlit is installed).
3. Put a valid three-class `best.pt` in `models/` → **Model Management → Load model** → status *loaded*, class table matches.
4. **Recorded Video Detection** → upload a short clip → Start. Check boxes, IDs, FPS, then Download CSV/JSON/video.
5. **Detection Event Logs** → rows appear; **Detection Analytics** → charts appear.
6. **Live Camera Detection** → Start camera. Mark live camera as *tested* only after you see frames from your real webcam.
7. `python scripts/offline_check.py`.

## Pages
* **Home Dashboard** – status badges and totals from real records. * **Recorded Video** / **Live Camera** – detection.
* **Object Tracking** – per-ID lifetime, temporary loss, trajectories. * **Detection Analytics** – charts.
* **Event Logs** – search/filter/export/delete. * **Dataset Management** – validate, import, YAML, frames, split.
* **Model Management** – load/unload, device, class validation. * **Training and Evaluation** – runs the scripts, shows real results only.
* **Settings** – thresholds, camera, device, retention, offline mode, privacy deletion. * **About Project**.

## Tips
* Confidence threshold: higher = fewer false alarms but more misses. Always review detections by eye.
* Frame skip 2–5 and processing width 640 speed up CPU processing a lot.
* Keep video privacy in mind: all data stays in `data/` and `outputs/`; delete it in Settings → Privacy.

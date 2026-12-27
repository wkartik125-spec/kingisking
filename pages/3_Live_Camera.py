"""Live Camera Detection using local OpenCV camera access (no WebRTC, no cloud, no recording)."""
import streamlit as st

from core.detector import DetectionParams
from utils.ui import init_page, model_ready

services = init_page("Live Camera Detection", "Local webcam via OpenCV. Streams are never recorded or uploaded.")
s = services.settings
cam = services.camera
ready = model_ready(services)

running = cam.is_running()
a, b, c = st.columns(3)
index = a.number_input("Camera index (0 = default webcam)", 0, 20, int(s.camera_index), disabled=running)
conf = b.slider("Confidence threshold", 0.05, 0.95, float(s.conf_threshold), 0.05, disabled=running)
chosen = c.multiselect("Target classes", list(services.class_names.values()),
                       default=[services.class_names[i] for i in s.selected_classes if i in services.class_names],
                       disabled=running)
log_events = st.checkbox("Log detection events to the local database", value=True, disabled=running)

b1, b2, _ = st.columns([1.6, 1.6, 3])   # narrower and Streamlit ellipsizes the labels
if b1.button("\u25B6 Start camera", type="primary", disabled=running or not ready):
    ids = [i for i, n in services.class_names.items() if n in chosen]
    params = DetectionParams(conf=conf, iou=s.iou_threshold, class_ids=ids or None, imgsz=s.imgsz, track=True,
                             smooth_window=s.smooth_window)
    started = cam.start(int(index), params, log_events, str(services.model_manager.model_path))
    if not started:
        st.error(cam.message)
    else:
        st.session_state.pop("cam_final", None)
        st.rerun()
if b2.button("\u23F9 Stop camera", disabled=not running):
    cam.stop()
    st.rerun()


def render_camera() -> None:
    snap = cam.snapshot()
    if snap["frame"] is not None:
        st.image(snap["frame"], channels="BGR", caption="Live annotated frame (AI predictions)")
    m = st.columns(4)
    m[0].metric("Processing FPS", f"{snap['fps']:.1f}")
    m[1].metric("Latency", f"{snap['latency_ms']:.0f} ms")
    m[2].metric("Objects in frame", sum(snap["frame_counts"].values()))
    m[3].metric("Frames processed", snap["frames"])
    t = st.columns(3)
    for col, name in zip(t, ("Drone", "Bird", "Helicopter")):
        col.metric(f"{name} (live count in frame)", snap["frame_counts"].get(name, 0),
                   help=f"Total detections this session: {snap['total_counts'].get(name, 0)}")
    if snap["status"] in ("disconnected", "error"):
        st.error(snap["message"])
    elif snap["status"] == "stopped":
        st.info("Camera stopped and released.")
    if not snap["running"] and st.session_state.get("cam_final") != (snap["session_id"], snap["status"]):
        st.session_state["cam_final"] = (snap["session_id"], snap["status"])
        st.rerun()


if cam.status != "idle" or running:
    st.fragment(render_camera, run_every=0.15 if running else None)()
else:
    st.caption("Press **Start camera** to begin. If it fails, check the camera index and that no other app uses the webcam.")
st.caption("Live webcam testing depends on your hardware; totals in the metric tooltips are per session.")

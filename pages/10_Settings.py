"""Application Settings + privacy tools."""
import streamlit as st

from config.settings import AppSettings
from utils.file_utils import delete_directory_contents
from utils.ui import init_page

services = init_page("Application Settings", "Saved locally in the SQLite database.")
s = services.settings
names = services.class_names

with st.form("settings"):
    a, b = st.columns(2)
    model_path = a.text_input("Model path", s.model_path)
    device = b.text_input("Inference device (auto / cpu / cuda:0)", s.device)
    c, d, e = st.columns(3)
    conf = c.slider("Confidence threshold", 0.05, 0.95, float(s.conf_threshold), 0.05)
    iou = d.slider("NMS IoU threshold", 0.1, 0.9, float(s.iou_threshold), 0.05)
    imgsz = e.number_input("Inference image size", 160, 2048, int(s.imgsz), step=32,
                           help="1280 is the tested default: aerial objects are tiny in normal video, and "
                                "detecting at 1280 finds far more of them than 640. Use 640 only if your "
                                "machine is too slow, and lower the confidence threshold back to 0.35 if you do.")
    f, g, h = st.columns(3)
    cam = f.number_input("Camera index", 0, 20, int(s.camera_index))
    width = g.number_input("Processing width (0 = original)", 0, 7680, int(s.process_width))
    skip = h.number_input("Frame skipping", 1, 120, int(s.frame_skip))
    smooth_win = st.number_input("Smooth class labels over N frames (0 = off)", 0, 300, int(s.smooth_window))
    i, j, k = st.columns(3)
    max_frames = i.number_input("Max frames per video (0 = unlimited)", 0, 10_000_000, int(s.max_frames))
    tracker = j.selectbox("Tracker", ["bytetrack", "iou_fallback"], index=0 if s.tracker_type == "bytetrack" else 1,
                          help="ByteTrack is preferred. iou_fallback is a simple backup, not ByteTrack.")
    codec = k.selectbox("Export codec", ["mp4v", "XVID", "MJPG"], index=["mp4v", "XVID", "MJPG"].index(s.video_codec)
                        if s.video_codec in ("mp4v", "XVID", "MJPG") else 0)
    classes = st.multiselect("Default target classes", list(names.values()),
                             default=[names[i_] for i_ in s.selected_classes if i_ in names])
    out_dir = st.text_input("Output folder", s.output_dir)
    l, m, n = st.columns(3)
    retention = l.number_input("Keep detection history for N days (0 = forever)", 0, 3650, int(s.retention_days))
    offline = m.checkbox("Offline mode", s.offline_mode)
    guard = n.checkbox("Network guard (block any non-local connection)", s.enforce_network_guard)
    auto_load = st.checkbox("Load the model automatically at start-up", s.auto_load_model)
    export_video = st.checkbox("Export annotated video by default", s.export_annotated_video)
    if st.form_submit_button("Save settings", type="primary"):
        new = AppSettings(model_path=model_path, auto_load_model=auto_load, conf_threshold=conf, iou_threshold=iou,
                          device=device, imgsz=int(imgsz), camera_index=int(cam), process_width=int(width),
                          frame_skip=int(skip), smooth_window=int(smooth_win), max_frames=int(max_frames),
                          selected_classes=[i_ for i_, n_ in names.items() if n_ in classes], tracker_type=tracker,
                          export_annotated_video=export_video, video_codec=codec, log_frame_metrics=s.log_frame_metrics,
                          output_dir=out_dir, retention_days=int(retention), offline_mode=offline,
                          enforce_network_guard=guard)
        for note in services.update_settings(new):
            st.warning(note)
        # The device and the model path were saved but never applied: YoloBackend.device is
        # only set by ModelManager.load, so detection kept running on the old device with the
        # old weights while the page said "Settings saved."  (`s` is still the old settings.)
        if (new.model_path, new.device) != (s.model_path, s.device) and \
                services.model_manager.status == "loaded":
            with st.spinner("Reloading the model with the new path/device..."):
                res = services.model_manager.load(new.model_path, new.device)
            (st.success if res.ok else st.error)(res.message)
        st.success("Settings saved.")

st.subheader("Privacy and local data")
st.caption("All data stays on this computer. Webcam streams are never recorded automatically.")
confirm = st.checkbox("I understand that deletion is permanent")
p1, p2, p3 = st.columns(3)
if p1.button("Delete detection history", disabled=not confirm):
    services.logger.delete_all()
    st.success("Detection history deleted.")
if p2.button("Delete exported videos & reports", disabled=not confirm):
    n = sum(delete_directory_contents(d) for d in (services.paths.videos_dir, services.paths.exports_dir))
    st.success(f"Removed {n} item(s).")
if p3.button("Clean temporary files", disabled=not confirm):
    st.success(f"Removed {delete_directory_contents(services.paths.tmp_dir)} item(s).")
if st.button("Reset settings to defaults", disabled=not confirm):
    services.db.delete_all_settings()
    services.update_settings(AppSettings())
    st.success("Defaults restored.")

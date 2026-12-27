"""Recorded Video Detection: upload, configure, process in a background thread, export."""
from pathlib import Path

import streamlit as st

from core.detector import DetectionParams
from core.event_logger import EventFilters
from core.video_processor import RunParams, VideoJob
from utils.file_utils import human_size, save_uploaded_bytes, validate_video_file
from utils.ui import init_page, model_ready
from utils.video_utils import format_duration, get_video_metadata

@st.cache_data(show_spinner=False)
def _cached_metadata(path: str, size: int, mtime: float):
    """get_video_metadata decodes a frame to detect corruption, which is too expensive to
    repeat on every rerun - the progress fragment reruns this page twice a second."""
    return get_video_metadata(path)


services = init_page("Recorded Video Detection", "Upload a video, detect and track aerial objects, export results.")
s = services.settings
ready = model_ready(services)

# ------------------------------------------------------------------ choose a video
st.subheader("1. Video")
up = st.file_uploader("Upload a video (MP4, AVI, MOV, MKV)", type=["mp4", "avi", "mov", "mkv"])
local = st.text_input("...or type the path of a video already on this computer", value="")
if up is not None:
    key = (up.name, up.size)
    if st.session_state.get("video_upload_key") != key:
        st.session_state["video_path"] = str(save_uploaded_bytes(up.getvalue(), services.paths.raw_dir, up.name))
        st.session_state["video_upload_key"] = key
elif local.strip():
    st.session_state["video_path"] = local.strip().strip('"')
    st.session_state.pop("video_upload_key", None)
else:
    # Both inputs are empty: clear the remembered path, or the page keeps offering to
    # process a video the uploader no longer shows.
    st.session_state.pop("video_path", None)
    st.session_state.pop("video_upload_key", None)
video_path = st.session_state.get("video_path")

meta = None
if video_path:
    ok, msg = validate_video_file(video_path)
    if not ok:
        st.error(msg)
    else:
        _stat = Path(video_path).stat()
        meta = _cached_metadata(str(video_path), _stat.st_size, _stat.st_mtime)
        if not meta.valid:
            st.error(meta.error)
        else:
            m = st.columns(5)
            m[0].metric("Resolution", f"{meta.width} x {meta.height}")
            m[1].metric("FPS", f"{meta.fps:.2f}")
            m[2].metric("Duration", format_duration(meta.duration_s) if meta.duration_s else "n/a")
            m[3].metric("Frames", meta.frame_count if meta.frame_count else "n/a")
            m[4].metric("File size", human_size(Path(video_path).stat().st_size))
            with st.expander("Preview original video"):
                try:
                    st.video(str(video_path))
                except Exception:  # some browsers cannot play AVI/MKV
                    st.caption("This browser cannot preview this format. Processing still works.")

# ------------------------------------------------------------------ settings
st.subheader("2. Detection settings")
a, b, c = st.columns(3)
conf = a.slider("Confidence threshold", 0.05, 0.95, float(s.conf_threshold), 0.05)
class_names = services.class_names
chosen = b.multiselect("Target classes", list(class_names.values()),
                       default=[class_names[i] for i in s.selected_classes if i in class_names])
width_opts = {"Original": 0, "640 px": 640, "960 px": 960, "1280 px": 1280}
cur = next((k for k, v in width_opts.items() if v == s.process_width), "Original")
width_label = c.selectbox("Processing width", list(width_opts), index=list(width_opts).index(cur))
d, e, f = st.columns(3)
skip = d.number_input("Frame skipping (1 = every frame)", 1, 120, int(s.frame_skip))
max_frames = e.number_input("Max frames to process (0 = all)", 0, 10_000_000, int(s.max_frames))
export = f.checkbox("Export annotated video", value=s.export_annotated_video)
smooth = st.number_input("Smooth class labels over N frames (0 = off, shows the most common label of each track)",
                         0, 300, int(s.smooth_window))

job = st.session_state.get("video_job")
running = bool(job and job.is_running())
b1, b2, _ = st.columns([1, 1, 4])
start = b1.button("\u25B6 Start processing", type="primary", disabled=running or not ready or meta is None or not meta.valid)
stop = b2.button("\u23F9 Stop", disabled=not running)

if start and meta is not None and meta.valid:
    ids = [i for i, n in class_names.items() if n in chosen]
    params = RunParams(conf=conf, iou=s.iou_threshold, class_ids=ids or None, imgsz=s.imgsz,
                       process_width=width_opts[width_label], frame_skip=int(skip), max_frames=int(max_frames),
                       export_video=export, codec=s.video_codec, track=True, log_metrics=s.log_frame_metrics,
                       smooth_window=int(smooth))
    job = VideoJob(services.video_processor, video_path, params, str(services.model_manager.model_path))
    st.session_state["video_job"] = job
    st.session_state.pop("video_job_final", None)
    job.start()
    st.rerun()
if stop and job:
    job.stop()


def render_job() -> None:
    job = st.session_state.get("video_job")
    if job is None:
        return
    snap = job.snapshot()
    info = snap["info"]
    if info is not None:
        total = info.total_frames
        frac = min(1.0, (info.frame_index + 1) / total) if total else 0.0
        st.progress(frac, text=f"Frame {info.frame_index + 1}" + (f" / {total}" if total else ""))
        st.image(info.annotated, channels="BGR", caption="Annotated frame (AI predictions)")
        m = st.columns(4)
        m[0].metric("Processing FPS", f"{info.fps:.1f}")
        m[1].metric("Latency / frame", f"{info.latency_ms:.0f} ms")
        m[2].metric("Frames processed", info.processed)
        m[3].metric("Objects in frame", len(info.detections))
        if info.detections:
            st.dataframe([{"class": d.class_name, "confidence": round(d.confidence, 3), "track_id": d.track_id}
                          for d in info.detections], hide_index=True)
    if snap["running"]:
        st.caption("Processing... you can press Stop at any time.")
    elif snap["status"] == "error":
        st.error(f"Processing failed: {snap['error']}")
    if not snap["running"] and st.session_state.get("video_job_final") != id(job):
        st.session_state["video_job_final"] = id(job)
        st.rerun()


st.subheader("3. Result")
st.fragment(render_job, run_every=0.5 if running else None)()

job = st.session_state.get("video_job")
if job and not job.is_running() and job.summary is not None:
    sm = job.summary
    (st.success if sm.status == "finished" else st.warning)(
        f"Session #{sm.session_id} {sm.status}. {sm.message}")
    k = st.columns(5)
    k[0].metric("Frames processed", sm.frames_processed)
    k[1].metric("Detections", sm.total_detections)
    k[2].metric("Unique track IDs", sm.unique_track_ids)
    k[3].metric("Avg FPS", f"{sm.avg_fps:.1f}")
    k[4].metric("Processing time", f"{sm.elapsed_s:.1f} s")
    st.write({n: c for n, c in sm.per_class.items()})
    if sm.raw_per_class and sm.raw_per_class != sm.per_class:
        st.caption(f"Raw model labels before smoothing: {sm.raw_per_class}. Report both numbers.")
    if sm.total_detections == 0:
        st.caption("No objects were detected above the confidence threshold. This is a real result, not an error.")
    flt = EventFilters(session_id=sm.session_id)
    base = services.paths.exports_dir / f"session_{sm.session_id}"
    # Write the exports once per session, not on every rerun: each rerun otherwise
    # re-queries every event of the session and rewrites both files.
    if st.session_state.get("video_export_for") != sm.session_id:
        services.logger.export_csv(base.with_suffix(".csv"), flt)
        services.logger.export_json(base.with_suffix(".json"), flt, extra={"session_summary": sm.to_dict()})
        st.session_state["video_export_for"] = sm.session_id
    d1, d2, d3 = st.columns(3)
    d1.download_button("Download detections (CSV)", base.with_suffix(".csv").read_bytes(),
                       file_name=base.with_suffix(".csv").name, mime="text/csv")
    d2.download_button("Download report (JSON)", base.with_suffix(".json").read_bytes(),
                       file_name=base.with_suffix(".json").name, mime="application/json")
    if sm.output_video and Path(sm.output_video).exists():
        size = Path(sm.output_video).stat().st_size
        st.caption(f"Annotated video saved locally: {sm.output_video} ({human_size(size)}). "
                   "If your browser cannot play it, open it with VLC.")
        if size < 400 * 1024 * 1024:
            # Behind a button: read_bytes() on every rerun pulled the whole file into RAM
            # each time a slider moved, which stalled the page on long exports.
            if d3.button("Prepare annotated video download"):
                st.session_state["video_dl"] = (sm.session_id, Path(sm.output_video).read_bytes())
            dl = st.session_state.get("video_dl")
            if dl and dl[0] == sm.session_id:
                d3.download_button("Download annotated video", dl[1],
                                   file_name=Path(sm.output_video).name)
elif job and job.snapshot()["status"] == "error":
    pass

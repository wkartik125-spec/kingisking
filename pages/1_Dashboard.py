"""Command view: the whole system on one page. Every number comes from real local records."""
from dataclasses import replace
from datetime import date, timedelta

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from config.settings import RESEARCH_TITLE
from core import analytics
from core.dataset_manager import list_images
from core.event_logger import EventFilters
from core.model_manager import LOADED
from utils import visualization as viz
from utils.ui import badge, init_page

services = init_page("\U0001F441\uFE0F EYES OF THE DEVIL", RESEARCH_TITLE)
mm = services.model_manager
s = services.settings

# ---------------------------------------------------------------- status strip
n_images = len(list_images(services.paths.dataset_dir)) if services.paths.dataset_dir.exists() else 0
cam = services.camera.snapshot()
c1, c2, c3, c4 = st.columns(4)
c1.markdown("**Model**<br>" + (badge(f"Loaded \u00b7 {mm.device}", "ok") if mm.status == LOADED else
                               badge("Custom three-class model not found", "bad") if mm.status == "not_found"
                               else badge("Not loaded", "warn")), unsafe_allow_html=True)
c2.markdown("**Live camera**<br>" + (badge("Running", "ok") if cam["running"] else badge("Idle", "info")),
            unsafe_allow_html=True)
c3.markdown("**Dataset**<br>" + (badge(f"{n_images} images", "info") if n_images else badge("No dataset yet", "warn")),
            unsafe_allow_html=True)
c4.markdown("**Offline mode**<br>" + (badge("ON", "ok") if s.offline_mode else badge("OFF", "warn")),
            unsafe_allow_html=True)
if mm.status != LOADED:
    st.info(mm.message)

# ---------------------------------------------------------------- scope + totals
# Lifetime totals only ever grow, so they stop meaning anything. Everything below is
# scoped, and the scope is stated on screen.
counts_all = services.logger.counts()
sessions = services.logger.list_sessions()
latest_sid = int(sessions.iloc[0]["id"]) if not sessions.empty else None
SCOPES = ["Latest session", "Today", "Last 7 days", "All time"]
scope = st.radio("Scope", SCOPES, index=0 if latest_sid else 3, horizontal=True,
                 label_visibility="collapsed")

flt = EventFilters()
scope_note = "every session ever recorded"
if scope == "Latest session" and latest_sid:
    flt = EventFilters(session_id=latest_sid)
    scope_note = f"session #{latest_sid}"
elif scope == "Today":
    flt = EventFilters(date_from=date.today().isoformat())
    scope_note = "today"
elif scope == "Last 7 days":
    flt = EventFilters(date_from=(date.today() - timedelta(days=6)).isoformat())
    scope_note = "the last 7 days"

# Count in SQL, and pull only the handful of rows the table and the 3D plot actually
# show. Counting a capped fetch reported 20,000 detections instead of 50,338.
scoped = services.logger.count_events(flt)
events = services.logger.get_events(replace(flt, limit=300))
metrics = services.logger.get_frame_metrics(latest_sid if scope == "Latest session" else None)
avg_lat = float(metrics["latency_ms"].dropna().mean()) if not metrics.empty and "latency_ms" in metrics else 0.0

# The throughput of the MOST RECENT run, not an average over every run ever made. The
# lifetime mean mixed slow CPU runs with GPU runs and read far below real performance.
last_fps = 0.0
if not sessions.empty and "avg_fps" in sessions.columns:
    v = pd.to_numeric(sessions["avg_fps"], errors="coerce").dropna()
    v = v[v > 0]
    last_fps = float(v.iloc[0]) if not v.empty else 0.0

per_class = scoped["per_class"]

k = st.columns(3)
k[0].metric("Sessions", f"{scoped['sessions']:,}", help=f"Sessions represented in {scope_note}.")
k[1].metric("Detections", f"{scoped['detections']:,}",
            help=f"Detections recorded in {scope_note}, counted in the database.")
k[2].metric("FPS, last run", f"{last_fps:.1f}" if last_fps else "n/a",
            help="Throughput of the most recent session. Not an average over every run: "
                 "that mixes CPU and GPU runs and understates real performance.")
k = st.columns(3)
k[0].metric("Drone", f"{int(per_class.get('Drone', 0)):,}")
k[1].metric("Bird", f"{int(per_class.get('Bird', 0)):,}")
k[2].metric("Helicopter", f"{int(per_class.get('Helicopter', 0)):,}")
st.caption(f"Showing {scope_note}. Lifetime totals: "
           f"{counts_all['sessions']:,} sessions, {counts_all['detections']:,} detections.")

# ---------------------------------------------------------------- airspace view
st.subheader("Airspace \u00b7 3D view")
try:
    components.html(viz.airspace_3d_html(events), height=530, scrolling=False)
except Exception as exc:  # noqa: BLE001 - a plot must never take the dashboard down
    st.caption(f"The airspace view could not be drawn: {exc}")

# ---------------------------------------------------------------- live + detector
left, right = st.columns([2, 1])
with left:
    st.subheader("Live camera")
    if cam["running"] and cam["frame"] is not None:
        st.image(cam["frame"], channels="BGR", caption="Live annotated frame (AI predictions)")
        m = st.columns(3)
        m[0].metric("FPS", f"{cam['fps']:.1f}")
        m[1].metric("Latency", f"{cam['latency_ms']:.0f} ms")
        m[2].metric("Objects in frame", sum(cam["frame_counts"].values()) if cam["frame_counts"] else 0)
    elif not sessions.empty:
        # The camera panel used to be a large empty box whenever the camera was idle.
        # Show what the last run actually did instead.
        last = sessions.iloc[0]
        st.caption("The camera is idle. Last completed run:")
        g = st.columns(3)
        g[0].metric("Session", f"#{int(last['id'])}")
        g[1].metric("Frames", f"{int(last.get('frames_processed') or 0):,}")
        g[2].metric("Detections", f"{int(last.get('total_detections') or 0):,}")
        st.write(f"**{last.get('source_name', 'unknown')}** \u00b7 {last.get('source_type', '')} "
                 f"\u00b7 {str(last.get('started_at', ''))[:19].replace('T', ' ')} "
                 f"\u00b7 status: {last.get('status', '')}")
        if cam.get("message"):
            st.caption(cam["message"])
        st.caption("Start a live run from **Live Camera Detection**, or process a file from "
                   "**Recorded Video Detection**.")
    else:
        st.caption("The camera is not running and nothing has been processed yet. "
                   "Start from **Recorded Video Detection** or **Live Camera Detection**.")
        if cam.get("message"):
            st.caption(cam["message"])

with right:
    st.subheader("Detector")
    st.dataframe(pd.DataFrame([
        {"Setting": "Model", "Value": str(mm.model_path.name if mm.model_path else "none")},
        {"Setting": "Device", "Value": str(mm.device)},
        {"Setting": "Inference size", "Value": f"{s.imgsz} px"},
        {"Setting": "Confidence", "Value": f"{s.conf_threshold:.2f}"},
        {"Setting": "IoU", "Value": f"{s.iou_threshold:.2f}"},
        {"Setting": "Tracker", "Value": str(s.tracker_type)},
        {"Setting": "Avg latency", "Value": f"{avg_lat:.0f} ms" if avg_lat else "n/a"},
    ]), hide_index=True, width="stretch")

# ---------------------------------------------------------------- distribution + recent
d_left, d_right = st.columns([1.2, 2])
with d_left:
    # No st.subheader here: the Plotly chart draws its own "Class distribution" title,
    # and two of them stacked up with the heading wrapping over two lines.
    dist = analytics.class_distribution(events, services.class_names)
    if dist["count"].sum():
        # The shared chart, so a class keeps the same colour everywhere in the app.
        # st.bar_chart drew all three bars in one blue.
        st.plotly_chart(viz.class_distribution_chart(dist), width="stretch")
    else:
        st.caption("No detections in this scope.")

with d_right:
    st.subheader("Recent detections")
    recent = events.head(12)
    if recent.empty:
        st.caption("Nothing in this scope yet. Process a recorded video or start the live camera.")
    else:
        # Raw ISO timestamps and 12-digit confidences are unreadable in a table.
        show = recent[["timestamp", "source_name", "frame_number", "class_name",
                       "confidence", "track_id"]].copy()
        show["timestamp"] = show["timestamp"].astype(str).str[11:19]
        show["confidence"] = pd.to_numeric(show["confidence"], errors="coerce").round(2)
        show["track_id"] = show["track_id"].apply(lambda v: "" if pd.isna(v) else f"#{int(v)}")
        show.columns = ["Time", "Source", "Frame", "Class", "Conf.", "Track"]
        st.dataframe(show, hide_index=True, width="stretch")

# ---------------------------------------------------------------- sessions
st.subheader("Recent sessions")
if sessions.empty:
    st.caption("No sessions yet.")
else:
    cols = [c for c in ["id", "source_type", "source_name", "started_at", "status",
                        "frames_processed", "total_detections", "avg_fps"] if c in sessions.columns]
    st.dataframe(sessions[cols].head(8), hide_index=True, width="stretch")

# ---------------------------------------------------------------- the other pages
with st.expander("Other pages"):
    nav = st.columns(4)
    links = [("pages/2_Recorded_Video.py", "Recorded video"), ("pages/3_Live_Camera.py", "Live camera"),
             ("pages/4_Tracking.py", "Tracking"), ("pages/5_Analytics.py", "Analytics"),
             ("pages/6_Event_Logs.py", "Event logs"), ("pages/7_Dataset_Management.py", "Datasets"),
             ("pages/8_Model_Management.py", "Models"), ("pages/9_Training_Evaluation.py", "Training / Evaluation"),
             ("pages/10_Settings.py", "Settings"), ("pages/11_About.py", "About")]
    for i, (path, label) in enumerate(links):
        with nav[i % 4]:
            try:
                st.page_link(path, label=label)
            except Exception:
                # Not registered in this context (page run on its own, or renamed). Never let one
                # broken shortcut take down the dashboard.
                st.caption(label)

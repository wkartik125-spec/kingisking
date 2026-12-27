"""Detection Analytics (Plotly + Pandas on real local records only)."""
import streamlit as st

from core import analytics
from core.event_logger import EventFilters
from utils import visualization as viz
from utils.ui import init_page

services = init_page("Detection Analytics", "Charts are built only from detections stored in the local database.")
sessions = services.logger.list_sessions()
options = {0: "All sessions"}
for r in sessions.itertuples():
    options[int(r.id)] = f"#{int(r.id)} - {r.source_name} ({r.status})"
choice = st.selectbox("Scope", list(options), format_func=lambda k: options[k])
sid = None if choice == 0 else choice
events = services.logger.get_events(EventFilters(session_id=sid))
metrics = services.logger.get_frame_metrics(sid)
if events.empty and metrics.empty:
    st.info("No detection records yet. Analytics will appear after a processing session stores real detections.")
    st.stop()

sm = analytics.summary(events, services.class_names)
k = st.columns(6)
k[0].metric("Total detections", sm["total_detections"])
k[1].metric("Drone", sm["per_class"]["Drone"])
k[2].metric("Bird", sm["per_class"]["Bird"])
k[3].metric("Helicopter", sm["per_class"]["Helicopter"])
k[4].metric("Unique track IDs", sm["unique_tracks"] if sm["has_tracking_ids"] else "n/a")
k[5].metric("Mean confidence", f"{sm['mean_confidence']:.2f}")

l, r = st.columns(2)
l.plotly_chart(viz.class_distribution_chart(analytics.class_distribution(events, services.class_names)))
r.plotly_chart(viz.confidence_chart(analytics.confidence_histogram(events)))
if not events.empty:
    if sid is not None:
        bin_size = st.slider("Frames per bucket", 1, 300, 30)
        st.plotly_chart(viz.over_time_chart(analytics.detections_per_frame_bin(events, bin_size), "frame_bin",
                                            "Detections over time (by frame number)"))
    else:
        st.plotly_chart(viz.over_time_chart(analytics.detections_over_time(events, "1min"), "time",
                                            "Detections over time (per minute)"))
perf = analytics.performance_summary(metrics)
if perf["frames"]:
    p = st.columns(4)
    p[0].metric("Mean FPS", f"{perf['mean_fps']:.1f}")
    p[1].metric("Mean latency", f"{perf['mean_latency_ms']:.0f} ms")
    p[2].metric("95th pct latency", f"{perf['p95_latency_ms']:.0f} ms")
    p[3].metric("Frames timed", perf["frames"])
    st.plotly_chart(viz.fps_latency_chart(metrics))
else:
    st.caption("No frame timing stored for this scope.")

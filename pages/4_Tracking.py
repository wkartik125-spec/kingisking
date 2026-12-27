"""Object Tracking: per-ID summaries from real event records."""
import streamlit as st

from core import analytics
from core.event_logger import EventFilters
from utils import visualization as viz
from utils.ui import init_page

services = init_page("Object Tracking", "ByteTrack IDs recorded during processing sessions.")
st.caption(f"Tracker: **{services.settings.tracker_type}** (config: config/bytetrack.yaml). IDs are only meaningful inside "
           "one session; a lost object that reappears may receive a new ID. Identity continuity is never guaranteed.")

sessions = services.logger.list_sessions()
if sessions.empty:
    st.info("No sessions yet. Process a video or use the live camera first.")
    st.stop()
labels = {int(r.id): f"#{int(r.id)} - {r.source_name} ({r.status}, {r.started_at[:19]})" for r in sessions.itertuples()}
sid = st.selectbox("Session", list(labels), format_func=lambda k: labels[k])
events = services.logger.get_events(EventFilters(session_id=sid))
tracks = analytics.track_summary(events)
if tracks.empty:
    st.warning("This session has no tracking IDs (no detections, or tracking was disabled).")
    st.stop()

m = st.columns(3)
m[0].metric("Unique track IDs", len(tracks))
m[1].metric("Tracks with temporary loss", int((tracks["missing_frames"] > 0).sum()))
m[2].metric("Mean track length (frames)", f"{tracks['span_frames'].mean():.1f}")
st.dataframe(tracks.drop(columns=["session_id"]), hide_index=True)
st.plotly_chart(viz.track_timeline_chart(tracks))
paths = analytics.track_paths(events)
size = None
if events["frame_width"].notna().any():
    size = (int(events["frame_width"].dropna().iloc[0]), int(events["frame_height"].dropna().iloc[0]))
st.plotly_chart(viz.trajectories_chart(paths, size))
st.caption("'missing_frames' = frames between a track's first and last detection where it was not detected "
           "(temporary loss or skipped frames).")

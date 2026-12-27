"""Detection Event Logs: search, filter, export, delete."""
from datetime import date

import streamlit as st

from core.event_logger import EventFilters
from utils.ui import init_page

services = init_page("Detection Event Logs", "Every row below is a real stored detection event.")
sessions = services.logger.list_sessions()
c1, c2, c3 = st.columns(3)
classes = c1.multiselect("Class", list(services.class_names.values()))
sess_opts = {0: "All"} | {int(r.id): f"#{int(r.id)} {r.source_name}" for r in sessions.itertuples()}
sid = c2.selectbox("Session", list(sess_opts), format_func=lambda k: sess_opts[k])
search = c3.text_input("Search video / camera name")
d1, d2, d3 = st.columns(3)
use_dates = d1.checkbox("Filter by date")
dfrom = d2.date_input("From", value=date.today(), disabled=not use_dates)
dto = d3.date_input("To", value=date.today(), disabled=not use_dates)

flt = EventFilters(session_id=sid or None, class_names=classes or None, source_search=search or None,
                   date_from=dfrom.isoformat() if use_dates else None, date_to=dto.isoformat() if use_dates else None)
events = services.logger.get_events(flt)
st.caption(f"{len(events)} event(s) match.")
st.dataframe(events.head(5000), hide_index=True)
if len(events) > 5000:
    st.caption("Showing the newest 5000 rows. Exports contain all matching rows.")

e1, e2, _ = st.columns([1, 1, 3])
if not events.empty:
    # Both exports sit behind a button. They used to run on every rerun - each keystroke
    # in the search box serialized the whole result to CSV and wrote a JSON file to disk,
    # even for a user who never exports anything.
    if e1.button("Prepare CSV export"):
        st.session_state["log_csv"] = events.to_csv(index=False).encode("utf-8")
    if st.session_state.get("log_csv"):
        e1.download_button("Export CSV", st.session_state["log_csv"], "detection_events.csv", "text/csv")
    if e2.button("Prepare JSON export"):
        out = services.paths.exports_dir / "detection_events_filtered.json"
        services.logger.export_json(out, flt)
        st.session_state["log_json"] = out.read_bytes()
    if st.session_state.get("log_json"):
        e2.download_button("Export JSON", st.session_state["log_json"], "detection_events.json",
                           "application/json")

st.subheader("Delete local records")
with st.expander("Danger zone"):
    st.warning("Deleting is permanent. Exports you already saved are not affected.")
    confirm = st.checkbox("I understand")
    g1, g2 = st.columns(2)
    if g1.button("Delete events matching the filters above", disabled=not confirm):
        n = services.logger.delete_events(flt)
        st.success(f"Deleted {n} event(s).")
    if g2.button("Delete ALL sessions and events", disabled=not confirm):
        services.logger.delete_all()
        st.success("All local detection history deleted.")

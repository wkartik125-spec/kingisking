"""EYES OF THE DEVIL - entry point.  Run:  streamlit run app.py"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("YOLO_OFFLINE", "1")            # Ultralytics: never go online
os.environ.setdefault("YOLO_AUTOINSTALL", "False")    # never pip-install at runtime
os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")

import streamlit as st  # noqa: E402

st.set_page_config(page_title="EYES OF THE DEVIL", page_icon="\U0001F441\uFE0F", layout="wide",
                   initial_sidebar_state="expanded")

from utils.ui import apply_theme, get_services, sidebar_status  # noqa: E402

apply_theme()
services = get_services()
st.sidebar.markdown("## \U0001F441\uFE0F EYES OF THE DEVIL")
st.sidebar.caption("AI Aerial Object Detection & Tracking")

navigation = st.navigation([
    st.Page("pages/1_Dashboard.py", title="Home Dashboard", icon=":material/home:", default=True),
    st.Page("pages/2_Recorded_Video.py", title="Recorded Video Detection", icon=":material/movie:"),
    st.Page("pages/3_Live_Camera.py", title="Live Camera Detection", icon=":material/videocam:"),
    st.Page("pages/4_Tracking.py", title="Object Tracking", icon=":material/track_changes:"),
    st.Page("pages/5_Analytics.py", title="Detection Analytics", icon=":material/monitoring:"),
    st.Page("pages/6_Event_Logs.py", title="Detection Event Logs", icon=":material/list_alt:"),
    st.Page("pages/7_Dataset_Management.py", title="Dataset Management", icon=":material/dataset:"),
    st.Page("pages/8_Model_Management.py", title="Model Management", icon=":material/memory:"),
    st.Page("pages/9_Training_Evaluation.py", title="Training and Evaluation", icon=":material/model_training:"),
    st.Page("pages/10_Settings.py", title="Application Settings", icon=":material/settings:"),
    st.Page("pages/11_About.py", title="About Project", icon=":material/info:"),
])
sidebar_status(services)
navigation.run()

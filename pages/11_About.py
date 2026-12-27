"""About the project."""
import streamlit as st

from config.settings import (ACADEMIC_YEAR, DEPARTMENT, GUIDE, INSTITUTION, RESEARCH_TITLE, TEAM)
from utils.ui import init_page

init_page("About Project", RESEARCH_TITLE)
st.markdown(f"""
**Institution:** {INSTITUTION}  
**Department:** {DEPARTMENT}  
**Project guide:** {GUIDE}  
**Academic year:** {ACADEMIC_YEAR}

**Team:** {', '.join(TEAM)}

### What it does
Detects, classifies and tracks three aerial object classes: **Drone (0), Bird (1), Helicopter (2)** in recorded video and a
local webcam, logs events to SQLite, and shows analytics. Everything runs locally and offline.

### Intended use
Defensive visual monitoring and **human-reviewed decision support** only. It contains no radar integration, weapon
targeting, interception or autonomous response. A detection is an AI prediction, not a confirmed identification.

### Limitations
* A trained custom three-class model is required; none ships with this project.
* Accuracy, FPS and latency depend on your data and hardware and are measured only by real runs.
* Small, distant or blurred objects, glare, and bird/drone look-alikes can cause missed or wrong detections.
* Tracker IDs can change after an object is lost.
""")

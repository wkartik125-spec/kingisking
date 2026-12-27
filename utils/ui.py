"""Streamlit UI helpers shared by all pages (the only utils module that imports streamlit)."""
from __future__ import annotations

import streamlit as st

from config.settings import DISCLAIMER, RESEARCH_TITLE
from core.model_manager import LOADED
from core.services import Services, build_services

CSS = """
<style>
.block-container {padding-top: 1.4rem; max-width: 1400px;}
.eotd-header h1 {margin-bottom: 0; letter-spacing: .5px;}
.eotd-sub {color: #9fb0c9; margin-top: 2px; margin-bottom: 10px;}
.eotd-banner {background: #1a2740; border-left: 4px solid #f59e0b; padding: 8px 14px; border-radius: 6px;
              color: #fde7b0; font-size: 0.92rem; margin-bottom: 14px;}
.eotd-card {background: #111b2e; border: 1px solid #22314f; border-radius: 10px; padding: 14px 16px;}
.eotd-badge {display:inline-block; padding: 2px 10px; border-radius: 12px; font-size: .8rem; font-weight: 600;}
.eotd-ok {background:#12351f; color:#6ee7a0;} .eotd-warn {background:#3b2d0a; color:#fcd34d;}
.eotd-bad {background:#3b1414; color:#fca5a5;} .eotd-info {background:#13294b; color:#93c5fd;}
[data-testid="stMetric"] {background:#111b2e; border:1px solid #22314f; border-radius:10px; padding:10px 14px;}
[data-testid="stMetricValue"] {font-size: 1.9rem;}

/* Buttons: make the action obvious. Streamlit's defaults sit almost flat against this
   dark theme, so a primary action was hard to pick out from a plain one. */
   Do NOT set padding or min-height here: Streamlit sizes a button to its column, and
   extra padding makes it ellipsize its own label ("Start camera" became "Start ..."). */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
    border-radius: 9px; font-weight: 650; white-space: nowrap;
    border: 1px solid #3c5c80; background: #182e48; color: #e8eef6;
    transition: background .12s ease, border-color .12s ease, box-shadow .12s ease,
                transform .12s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover, .stFormSubmitButton > button:hover {
    background: #21405f; border-color: #5480ac; color: #ffffff; transform: translateY(-1px);
}
/* Streamlit has changed how it marks a primary button between versions, so match both
   the old kind="primary" attribute and the current stBaseButton-primary test id. */
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"],
.stButton > button[kind="primaryFormSubmit"],
button[data-testid="stBaseButton-primary"],
button[data-testid="stBaseButton-primaryFormSubmit"] {
    background: #f0a830; border-color: #f0a830; color: #0b1422; font-weight: 750;
    box-shadow: 0 6px 18px rgba(240,168,48,.28);
}
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover,
.stButton > button[kind="primaryFormSubmit"]:hover,
button[data-testid="stBaseButton-primary"]:hover,
button[data-testid="stBaseButton-primaryFormSubmit"]:hover {
    background: #ffc45e; border-color: #ffc45e; color: #0b1422;
    box-shadow: 0 10px 26px rgba(240,168,48,.44);
}
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible,
.stFormSubmitButton > button:focus-visible {outline: 3px solid #f0a830; outline-offset: 2px;}
.stButton > button:disabled, .stButton > button:disabled:hover {
    background: #16202f; border-color: #253349; color: #5d6b80; transform: none; box-shadow: none;
}
@media (prefers-reduced-motion: reduce) {
    .stButton > button, .stButton > button:hover, .stDownloadButton > button,
    .stDownloadButton > button:hover {transform: none; transition: none;}
}
</style>
"""


@st.cache_resource(show_spinner="Starting local services...")
def get_services() -> Services:
    return build_services()


def apply_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def badge(text: str, kind: str = "info") -> str:
    return f"<span class='eotd-badge eotd-{kind}'>{text}</span>"


def page_header(title: str, subtitle: str = "") -> None:
    st.markdown(f"<div class='eotd-header'><h1>{title}</h1></div>"
                f"<div class='eotd-sub'>{subtitle}</div>", unsafe_allow_html=True)


def disclaimer_banner() -> None:
    st.markdown(f"<div class='eotd-banner'>\u26a0\ufe0f {DISCLAIMER}</div>", unsafe_allow_html=True)


def init_page(title: str, subtitle: str = "") -> Services:
    apply_theme()
    services = get_services()
    page_header(title, subtitle)
    disclaimer_banner()
    return services


def model_ready(services: Services, show_message: bool = True) -> bool:
    ok = services.model_manager.is_ready
    if not ok and show_message:
        mm = services.model_manager
        if mm.status == "not_found":
            st.error("**Custom three-class model not found.** " + mm.message)
        else:
            st.warning(f"Model is not loaded: {mm.message} Open **Model Management** to load a model.")
        st.info("Model-dependent detection is disabled. Dataset, analytics, logs and settings still work.")
    return ok


def sidebar_status(services: Services) -> None:
    mm = services.model_manager
    st.sidebar.markdown("### Status")
    st.sidebar.markdown(badge("Model loaded", "ok") if mm.status == LOADED else
                        badge("Model not found", "bad") if mm.status == "not_found" else
                        badge("Model not loaded", "warn"), unsafe_allow_html=True)
    st.sidebar.markdown(badge("Offline mode ON", "ok") if services.settings.offline_mode else
                        badge("Offline mode OFF", "warn"), unsafe_allow_html=True)
    st.sidebar.caption(f"Device: {mm.device}")
    st.sidebar.caption(DISCLAIMER)

"""Model Management: locate, upload, load, validate, reload, unload."""
from pathlib import Path

import pandas as pd
import streamlit as st

from core.model_manager import LOADED, available_devices
from utils.file_utils import unique_path
from utils.ui import badge, init_page

services = init_page("Model Management", "Local YOLO weights only. Nothing is ever downloaded automatically.")
mm, s = services.model_manager, services.settings

path_text = st.text_input("Model path", value=s.model_path, help="Relative paths are inside the project folder.")
exists = mm.weights_exist(path_text)
st.markdown("Weights file: " + (badge("found", "ok") if exists else badge("missing", "bad")) +
            f" &nbsp; <code>{mm._abs(path_text)}</code>", unsafe_allow_html=True)
if not exists:
    st.error("**Custom three-class model not found.** " + mm.missing_model_help(path_text))

c1, c2 = st.columns(2)
devices = available_devices()
device = c1.selectbox("Inference device", devices, index=devices.index(s.device) if s.device in devices else 0,
                      help="'auto' uses a CUDA GPU if PyTorch can see one, otherwise the CPU.")
conf = c2.slider("Default confidence threshold", 0.05, 0.95, float(s.conf_threshold), 0.05)

up = st.file_uploader("Upload a .pt file from this computer into models/", type=["pt"])
st.caption("Only load model files you trust: .pt files can contain code (PyTorch pickle).")
if up is not None and st.button("Save uploaded model to models/"):
    target = unique_path(services.paths.models_dir, Path(up.name).name)
    target.write_bytes(up.getvalue())
    st.success(f"Saved: {target}. Set the model path above to this file and press Load.")

b1, b2, b3, b4 = st.columns(4)
if b1.button("Load model", type="primary"):
    new = s.__class__.from_dict({**s.to_dict(), "model_path": path_text, "device": device, "conf_threshold": conf})
    services.update_settings(new)
    with st.spinner("Loading model..."):
        res = mm.load(path_text, device)
    (st.success if res.ok else st.error)(res.message)
if b2.button("Reload"):
    res = mm.reload(device)
    (st.success if res.ok else st.error)(res.message)
if b3.button("Unload"):
    mm.unload()
    st.info("Model unloaded and memory released.")
if b4.button("Save settings only"):
    services.update_settings(s.__class__.from_dict({**s.to_dict(), "model_path": path_text, "device": device,
                                                    "conf_threshold": conf}))
    st.success("Saved.")

st.subheader("Current model")
m = st.columns(3)
m[0].metric("Status", mm.status.replace("_", " "))
m[1].metric("Device", mm.device)
m[2].metric("Classes", len(mm.class_names))
st.write(mm.message)
if mm.class_names:
    st.dataframe(pd.DataFrame({"class_id": list(mm.class_names), "model_class_name": list(mm.class_names.values()),
                               "expected": [services.class_names.get(k, "-") for k in mm.class_names]}), hide_index=True)
    if mm.status == LOADED:
        st.success("Class mapping validated: {0: Drone, 1: Bird, 2: Helicopter}.")
st.info("A general COCO model is rejected on purpose: it cannot detect Drone / Helicopter as defined here, and must "
        "never be presented as a verified detector.")

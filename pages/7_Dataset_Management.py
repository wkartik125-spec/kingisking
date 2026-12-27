"""Dataset Management: import, validate, YAML, frame extraction, split by recording."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from core import dataset_manager as dm
from utils.file_utils import save_uploaded_bytes
from utils.ui import init_page

services = init_page("Dataset Management", "Local YOLO datasets. Classes: 0 Drone, 1 Bird, 2 Helicopter.")
paths = services.paths
root_text = st.text_input("Dataset folder", value=str(paths.dataset_dir))
root = Path(root_text)
st.caption("Layout: images/{train,val,test} and labels/{train,val,test}. Never assume a dataset has the right classes; "
           "check labels, licence and suitability yourself.")

t1, t2, t3, t4 = st.tabs(["Validate", "Import", "Extract frames", "Split by recording"])

with t1:
    check_img = st.checkbox("Also open every image to detect unreadable files (slower)", value=True)
    if st.button("Validate dataset", type="primary"):
        rep = dm.validate_dataset(root, services.class_names, check_images=check_img)
        st.session_state["dataset_report"] = rep
        jp, cp = dm.save_report(rep, paths.reports_dir)
        services.db.execute("INSERT INTO dataset_reports(dataset_path, created_at, image_count, issues_count, report_json) "
                            "VALUES(?, datetime('now'), ?, ?, ?)",
                            (str(root), rep.image_count, rep.issues_count, json.dumps(rep.to_dict())))
        st.caption(f"Reports saved: {jp.name}, {cp.name} in outputs/reports")
    rep = st.session_state.get("dataset_report")
    if rep:
        m = st.columns(4)
        m[0].metric("Images", rep.image_count); m[1].metric("Label files", rep.label_count)
        m[2].metric("Boxes", rep.total_boxes); m[3].metric("Issues found", rep.issues_count)
        st.write("**Class counts**", rep.class_counts)
        st.write("**Images per split**", rep.images_per_split)
        for w in rep.warnings:
            st.warning(w)
        for title, items in [("Missing labels", rep.missing_labels), ("Orphan labels", rep.orphan_labels),
                             ("Invalid class IDs", rep.invalid_class_ids), ("Invalid boxes", rep.invalid_boxes),
                             ("Unreadable images", rep.unreadable_images), ("Leakage between splits", rep.leakage_groups)]:
            if items:
                with st.expander(f"{title} ({len(items)})"):
                    st.write(items[:200])
        if rep.class_counts:
            st.bar_chart(pd.Series(rep.class_counts))
    if st.button("Create dataset YAML (training/dataset.yaml)"):
        out = dm.create_dataset_yaml(root, paths.dataset_yaml, services.class_names)
        st.success(f"Written: {out}")
        st.code(out.read_text(encoding="utf-8"), language="yaml")

with t2:
    st.write("Copy local images and YOLO labels (same file name, .txt) into the dataset.")
    src_i = st.text_input("Source images folder")
    src_l = st.text_input("Source labels folder (empty = same as images folder)")
    split = st.selectbox("Target split", list(dm.SPLITS))
    if st.button("Import files"):
        try:
            st.success(dm.import_local_files(src_i, root, split, src_l or None))
        except (OSError, ValueError) as exc:
            st.error(str(exc))
    up = st.file_uploader("...or upload a few images", type=["jpg", "jpeg", "png", "bmp"], accept_multiple_files=True)
    if up and st.button("Save uploaded images to unsplit folder"):
        for f in up:
            save_uploaded_bytes(f.getvalue(), root / "unsplit" / "images", f.name)
        st.success(f"Saved {len(up)} image(s) in {root / 'unsplit' / 'images'}")

with t3:
    vid = st.text_input("Local video path", key="ef_video")
    every = st.number_input("Save one frame every N frames", 1, 1000, 30)
    mx = st.number_input("Max frames (0 = no limit)", 0, 100000, 0)
    if st.button("Extract frames"):
        try:
            st.success(dm.extract_frames(vid, paths.frames_dir, int(every), int(mx)))
        except (OSError, ValueError) as exc:
            st.error(str(exc))

with t4:
    st.write("Splits whole recordings into train/val/test so frames of one video never appear in two splits.")
    src = st.text_input("Folder with labelled images + .txt labels", value=str(paths.annotated_dir))
    cols = st.columns(3)
    tr, va, te = cols[0].number_input("Train", 0.0, 1.0, 0.7), cols[1].number_input("Val", 0.0, 1.0, 0.2), \
        cols[2].number_input("Test", 0.0, 1.0, 0.1)
    if st.button("Split into dataset"):
        imgs = dm.list_images(src)
        if not imgs:
            st.error("No images found in that folder.")
        elif abs(tr + va + te - 1.0) > 1e-6:
            st.error("Ratios must add up to 1.0")
        else:
            if len({dm.group_key(p.name) for p in imgs}) == len(imgs):
                st.warning("File names carry no recording information: each image counts as its own group, so "
                           "frames of one video may be split apart. Use frames from the extraction tool.")
            st.success(dm.apply_split(dm.split_by_group(imgs, (tr, va, te)), src, root))

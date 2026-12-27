"""Training and Evaluation: launches the local scripts as subprocesses and shows real results only."""
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from utils import visualization as viz
from utils.ui import init_page

services = init_page("Training and Evaluation", "Runs training/train.py and training/evaluate.py on this computer.")
root, logs = services.paths.root, services.paths.logs_dir
st.warning("No accuracy, precision, recall, mAP or FPS value is shown here unless a real run on your own data produced it. "
           "Training settings below are provisional starting points, not completed experiments.")


def tail(path: Path, n: int = 40) -> str:
    if not path or not Path(path).exists():
        return ""
    return "\n".join(Path(path).read_text(encoding="utf-8", errors="replace").splitlines()[-n:])


def launch(key: str, cmd: list, log_name: str) -> None:
    log_path = logs / f"{log_name}_{datetime.now():%Y%m%d_%H%M%S}.log"
    fh = open(log_path, "w", encoding="utf-8")
    try:
        proc = subprocess.Popen(cmd, cwd=str(root), stdout=fh, stderr=subprocess.STDOUT)
    except OSError:
        fh.close()      # a failed Popen used to leave the log file handle open forever
        raise
    st.session_state[key] = {"proc": proc, "log": str(log_path), "fh": fh}


def render_proc(key: str) -> None:
    run = st.session_state.get(key)
    if not run:
        return
    code = run["proc"].poll()
    if code is None:
        st.info("Running... (this page refreshes automatically)")
    else:
        run["fh"].close()
        (st.success if code == 0 else st.error)(f"Finished with exit code {code}.")
    st.code(tail(run["log"]) or "(no output yet)")


tab_train, tab_eval = st.tabs(["Training", "Evaluation"])
with tab_train:
    c = st.columns(3)
    data = c[0].text_input("Dataset YAML", value=str(services.paths.dataset_yaml))
    weights = c[1].text_input("Local base weights (.pt)", value="models/base/yolo11n.pt",
                              help="Must already exist on disk. The script never downloads weights.")
    device = c[2].selectbox("Device", ["auto", "cpu", "cuda:0"], key="tr_dev")
    d = st.columns(4)
    epochs = d[0].number_input("Epochs", 1, 1000, 50)
    imgsz = d[1].number_input("Image size", 160, 2048, 640, step=32)
    batch = d[2].number_input("Batch size", -1, 256, 16)
    lr0 = d[3].number_input("Learning rate (lr0)", 0.0001, 1.0, 0.01, format="%.4f")
    running = "train_run" in st.session_state and st.session_state["train_run"]["proc"].poll() is None
    b1, b2, _ = st.columns([1, 1, 4])
    if b1.button("Start training", type="primary", disabled=running):
        launch("train_run", [sys.executable, "training/train.py", "--data", data, "--weights", weights,
                             "--epochs", str(epochs), "--imgsz", str(imgsz), "--batch", str(batch),
                             "--lr0", str(lr0), "--device", device], "train")
        st.rerun()
    if b2.button("Stop training", disabled=not running):
        st.session_state["train_run"]["proc"].terminate()
    st.fragment(lambda: render_proc("train_run"), run_every=3 if running else None)()
    runs = sorted((p for p in services.paths.training_dir.glob("*") if (p / "results.csv").exists()), reverse=True)
    if runs:
        pick = st.selectbox("Finished run", runs, format_func=lambda p: p.name)
        df = pd.read_csv(pick / "results.csv")
        df.columns = [c.strip() for c in df.columns]
        st.plotly_chart(viz.training_curves_chart(df))
        st.dataframe(df.tail(5), hide_index=True)
        st.caption(f"Weights: {pick / 'weights' / 'best.pt'}. Copy to models/best.pt to use it.")

with tab_eval:
    c = st.columns(3)
    ew = c[0].text_input("Weights", value=services.settings.model_path)
    ed = c[1].text_input("Dataset YAML", value=str(services.paths.dataset_yaml), key="ev_yaml")
    split = c[2].selectbox("Split", ["val", "test"])
    erunning = "eval_run" in st.session_state and st.session_state["eval_run"]["proc"].poll() is None
    if st.button("Run evaluation", disabled=erunning):
        launch("eval_run", [sys.executable, "training/evaluate.py", "--weights", ew, "--data", ed, "--split", split],
               "evaluate")
        st.rerun()
    st.fragment(lambda: render_proc("eval_run"), run_every=3 if erunning else None)()
    reports = sorted(services.paths.reports_dir.glob("evaluation_*.json"), reverse=True)
    if reports:
        rep = json.loads(reports[0].read_text(encoding="utf-8"))
        st.caption(f"Latest evaluation file: {reports[0].name}")
        st.dataframe(pd.DataFrame([rep["overall"]]), hide_index=True)
        st.dataframe(pd.DataFrame(rep["per_class"]), hide_index=True)
        st.caption("Tracking metrics (IDF1, HOTA, ID switches): not computed, no tracking ground truth available.")
    else:
        st.info("No evaluation report yet.")

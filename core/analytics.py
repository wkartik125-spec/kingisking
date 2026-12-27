"""Analytics on real event records (Pandas/NumPy only; no random or fake data)."""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from config.settings import DEFAULT_CLASS_NAMES

CLASS_ORDER = [DEFAULT_CLASS_NAMES[i] for i in sorted(DEFAULT_CLASS_NAMES)]


def class_order(class_names: Optional[Dict[int, str]] = None) -> list:
    """Class names in id order.

    Pass services.class_names. The rest of the app honours config/classes.yaml, and
    events store those names; counting against the built-in names instead returns zero
    for every class the moment someone renames one in the yaml.
    """
    names = class_names or DEFAULT_CLASS_NAMES
    return [names[i] for i in sorted(names)]


def summary(events: pd.DataFrame, class_names: Optional[Dict[int, str]] = None) -> Dict[str, Any]:
    order = class_order(class_names)
    per_class = {c: int((events["class_name"] == c).sum()) if len(events) else 0 for c in order}
    tracks = events["track_id"].dropna() if len(events) else pd.Series(dtype=float)
    unique_tracks = int(events.dropna(subset=["track_id"])[["session_id", "track_id"]].drop_duplicates().shape[0]) \
        if len(events) else 0
    return {"total_detections": int(len(events)), "per_class": per_class,
            "unique_tracks": unique_tracks, "has_tracking_ids": bool(len(tracks)),
            "mean_confidence": float(events["confidence"].mean()) if len(events) else 0.0}


def class_distribution(events: pd.DataFrame,
                       class_names: Optional[Dict[int, str]] = None) -> pd.DataFrame:
    order = class_order(class_names)
    counts = events["class_name"].value_counts() if len(events) else pd.Series(dtype=int)
    return pd.DataFrame({"class_name": order,
                         "count": [int(counts.get(c, 0)) for c in order]})


def detections_per_frame_bin(events: pd.DataFrame, bin_size: int = 30) -> pd.DataFrame:
    """Detections per class per block of `bin_size` frames (use for ONE session)."""
    if events.empty:
        return pd.DataFrame(columns=["frame_bin", "class_name", "count"])
    df = events.copy()
    df["frame_bin"] = (df["frame_number"] // max(1, bin_size)) * max(1, bin_size)
    return df.groupby(["frame_bin", "class_name"]).size().reset_index(name="count")


def detections_over_time(events: pd.DataFrame, freq: str = "1min") -> pd.DataFrame:
    """Detections per class per time bucket based on the event timestamps."""
    if events.empty:
        return pd.DataFrame(columns=["time", "class_name", "count"])
    df = events.copy()
    df["time"] = pd.to_datetime(df["timestamp"]).dt.floor(freq)
    return df.groupby(["time", "class_name"]).size().reset_index(name="count")


def confidence_histogram(events: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    edges = np.linspace(0.0, 1.0, bins + 1)
    if events.empty:
        counts = np.zeros(bins, dtype=int)
    else:
        counts, _ = np.histogram(events["confidence"].astype(float), bins=edges)
    labels = [f"{edges[i]:.1f}-{edges[i + 1]:.1f}" for i in range(bins)]
    return pd.DataFrame({"confidence_bin": labels, "count": counts.astype(int),
                         "bin_left": edges[:-1], "bin_right": edges[1:]})


def performance_summary(frame_metrics: pd.DataFrame) -> Dict[str, float]:
    if frame_metrics.empty:
        return {"frames": 0, "mean_fps": 0.0, "mean_latency_ms": 0.0, "p95_latency_ms": 0.0,
                "max_latency_ms": 0.0}
    lat = frame_metrics["latency_ms"].astype(float)
    fps = frame_metrics["fps"].dropna().astype(float)
    return {"frames": int(len(frame_metrics)),
            "mean_fps": float(fps.mean()) if len(fps) else 0.0,
            "mean_latency_ms": float(lat.mean()),
            "p95_latency_ms": float(np.percentile(lat, 95)),
            "max_latency_ms": float(lat.max())}


def track_summary(events: pd.DataFrame) -> pd.DataFrame:
    """One row per (session, track ID). `missing_frames` counts frames inside the track's
    lifetime where it was NOT detected, i.e. temporary losses."""
    cols = ["session_id", "track_id", "class_name", "first_frame", "last_frame", "span_frames",
            "detections", "missing_frames", "mean_confidence"]
    if events.empty or events["track_id"].dropna().empty:
        return pd.DataFrame(columns=cols)
    df = events.dropna(subset=["track_id"]).copy()
    df["track_id"] = df["track_id"].astype(int)
    rows = []
    for (sid, tid), g in df.groupby(["session_id", "track_id"]):
        frames = g["frame_number"].astype(int)
        first, last = int(frames.min()), int(frames.max())
        span = last - first + 1
        uniq = int(frames.nunique())
        rows.append({"session_id": int(sid), "track_id": int(tid),
                     "class_name": g["class_name"].mode().iloc[0],
                     "first_frame": first, "last_frame": last, "span_frames": span,
                     "detections": int(len(g)), "missing_frames": int(span - uniq),
                     "mean_confidence": float(g["confidence"].mean())})
    return pd.DataFrame(rows, columns=cols).sort_values(["session_id", "track_id"]).reset_index(drop=True)


def track_paths(events: pd.DataFrame) -> pd.DataFrame:
    """Box centre per detection for trajectory plots."""
    if events.empty or events["track_id"].dropna().empty:
        return pd.DataFrame(columns=["session_id", "track_id", "frame_number", "cx", "cy", "class_name"])
    df = events.dropna(subset=["track_id"]).copy()
    df["track_id"] = df["track_id"].astype(int)
    df["cx"] = (df["x1"] + df["x2"]) / 2.0
    df["cy"] = (df["y1"] + df["y2"]) / 2.0
    return df.sort_values(["session_id", "track_id", "frame_number"])[
        ["session_id", "track_id", "frame_number", "cx", "cy", "class_name"]]

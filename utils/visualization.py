"""Drawing (OpenCV) and chart builders (Plotly, imported lazily)."""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd

from config.settings import DEFAULT_CLASS_COLORS

NAVY = "#0b1220"
PANEL = "#111b2e"
TEXT = "#e6edf7"
CLASS_HEX = {"Drone": "#e74c3c", "Bird": "#2ecc71", "Helicopter": "#ffa500"}


def airspace_3d_html(events: pd.DataFrame, tilt: int = 62, height: int = 430, limit: int = 8) -> str:
    """A perspective plot of the most recent tracks, one marker per track.

    IMPORTANT, and said on the plot itself: this is NOT measured range or altitude. The
    system has one camera and no depth sensor, so position here is derived from where the
    box sits in the frame and how large it is - bearing from the box centre, apparent
    distance from box area, height from the box's vertical position. It is a way of seeing
    the spread of current tracks, not a geolocation.
    """
    need = {"class_name", "x1", "y1", "x2", "y2", "frame_width", "frame_height"}
    rows = []
    if not events.empty and need.issubset(set(events.columns)):
        df = events.dropna(subset=["x1", "y1", "x2", "y2"])
        if "track_id" in df.columns:
            df = df.drop_duplicates(subset=["session_id", "track_id"]) if "session_id" in df.columns \
                else df.drop_duplicates(subset=["track_id"])
        for r in df.head(limit).itertuples():
            fw = float(getattr(r, "frame_width", 0) or 0) or 640.0
            fh = float(getattr(r, "frame_height", 0) or 0) or 360.0
            cx = (float(r.x1) + float(r.x2)) / 2.0 / fw           # 0..1 across the frame
            cy = (float(r.y1) + float(r.y2)) / 2.0 / fh           # 0 = top of frame
            area = abs((float(r.x2) - float(r.x1)) * (float(r.y2) - float(r.y1))) / (fw * fh)
            near = min(1.0, (area ** 0.5) * 6.0)                  # bigger box = nearer
            size = int(round(9 + near * 11))
            left = 50.0 + (cx - 0.5) * (34.0 + near * 30.0)
            top = 26.0 + cy * 56.0
            colour = CLASS_HEX.get(str(r.class_name), "#9db4ce")
            conf = float(getattr(r, "confidence", 0.0) or 0.0)
            tid = getattr(r, "track_id", None)
            rows.append(
                f'<div style="position:absolute;left:{left:.1f}%;top:{top:.1f}%;width:0;height:0">'
                f'<div style="position:absolute;left:50%;top:50%;width:{size}px;height:{size}px;'
                f'margin-left:{-size / 2:.0f}px;margin-top:{-size / 2:.0f}px;border-radius:50%;'
                f'background:{colour};box-shadow:0 0 0 {2 + int(near * 3)}px {colour}33"></div>'
                f'<div style="position:absolute;left:50%;top:50%;width:1px;height:{int(18 + (1 - cy) * 70)}px;'
                f'background:{colour};opacity:.34;transform:translateX(-50%)"></div>'
                f'<div style="position:absolute;left:calc(50% + 14px);top:-9px;white-space:nowrap;'
                f'background:rgba(9,18,30,.88);border:1px solid {colour};border-radius:7px;padding:3px 8px;'
                f'font:600 11px Inter,system-ui,sans-serif;color:{colour}">{r.class_name}'
                f'<span style="color:#a9bdd4;font-weight:400;margin-left:6px">'
                f'{"#" + str(int(tid)) + " " if tid == tid and tid is not None else ""}{conf:.2f}</span></div></div>')

    empty = ('<p style="position:absolute;inset:0;display:flex;align-items:center;justify-content:center;'
             'margin:0;color:#73879f;font:13px Inter,system-ui,sans-serif">No tracked detections yet</p>')
    return f"""<div style="font-family:Inter,system-ui,sans-serif;background:#0d1a2a;border:1px solid #1e2e44;
     border-radius:14px;overflow:hidden">
  <div style="position:relative;height:{height}px;
       background:radial-gradient(130% 95% at 50% 102%, #16304c 0%, #0d1a2a 62%);overflow:hidden">
    <div style="position:absolute;left:0;right:0;bottom:0;height:300px;perspective:760px;perspective-origin:50% 0%">
      <div style="position:absolute;inset:0;transform:rotateX({tilt}deg);transform-origin:50% 0%;
           background-image:linear-gradient(to right, rgba(94,142,190,.30) 1px, transparent 1px),
                            linear-gradient(to bottom, rgba(94,142,190,.30) 1px, transparent 1px);
           background-size:68px 68px"></div>
    </div>
    <div style="position:absolute;left:0;right:0;top:130px;height:1px;
         background:linear-gradient(to right, transparent, rgba(143,178,214,.55), transparent)"></div>
    <div style="position:absolute;left:50%;bottom:-158px;width:360px;height:360px;margin-left:-180px">
      <div style="position:absolute;inset:0;border-radius:50%;border:1px solid rgba(94,142,190,.28)"></div>
      <div style="position:absolute;inset:60px;border-radius:50%;border:1px solid rgba(94,142,190,.22)"></div>
      <div style="position:absolute;inset:120px;border-radius:50%;border:1px solid rgba(94,142,190,.18)"></div>
    </div>
    {''.join(rows) if rows else empty}
    <div style="position:absolute;left:50%;bottom:14px;transform:translateX(-50%);text-align:center">
      <div style="width:13px;height:13px;border-radius:3px;background:#e8eef6;margin:0 auto"></div>
      <p style="margin:5px 0 0;font-size:10.5px;letter-spacing:.09em;text-transform:uppercase;
           color:#8fa3bc">Camera</p>
    </div>
  </div>
  <p style="margin:0;padding:11px 16px;border-top:1px solid #1e2e44;font-size:11.5px;color:#8fa3bc;line-height:1.5">
    Positions come from where each box sits in the frame and how large it is &mdash; bearing from the box centre,
    apparent distance from its area. With one camera and no depth sensor these are <strong>not</strong> measured
    range or altitude.
  </p>
</div>"""


# ---------------------------------------------------------------- OpenCV drawing
def draw_detections(frame: np.ndarray, detections: Sequence, colors: Optional[Dict[int, Tuple[int, int, int]]] = None,
                    show_conf: bool = True, show_id: bool = True) -> np.ndarray:
    """Draw boxes, class names, confidence and tracking IDs on a COPY of the frame."""
    colors = colors or DEFAULT_CLASS_COLORS
    out = frame.copy()
    h, w = out.shape[:2]
    thickness = max(1, int(round(min(h, w) / 300)))
    scale = max(0.4, min(h, w) / 900)
    for d in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in d.bbox]
        color = tuple(int(c) for c in colors.get(d.class_id, (200, 200, 200)))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
        label = d.class_name
        if show_id and d.track_id is not None:
            label += f" #{d.track_id}"
        if show_conf:
            label += f" {d.confidence:.2f}"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        top = max(0, y1 - th - base - 2)
        cv2.rectangle(out, (x1, top), (x1 + tw + 4, top + th + base + 2), color, -1)
        cv2.putText(out, label, (x1 + 2, top + th + 1), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (255, 255, 255), thickness, cv2.LINE_AA)
    return out


def draw_hud(frame: np.ndarray, lines: Sequence[str]) -> np.ndarray:
    """Small text block in the top-left corner (used by live camera)."""
    out = frame.copy()
    scale = max(0.45, min(out.shape[:2]) / 900)
    y = int(24 * scale / 0.5)
    for line in lines:
        cv2.putText(out, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
        y += int(22 * scale / 0.5)
    return out


# ---------------------------------------------------------------- Plotly charts
def _style(fig, title: str, height: int = 340):
    fig.update_layout(title=title, template="plotly_dark", paper_bgcolor=PANEL, plot_bgcolor=PANEL,
                      font=dict(color=TEXT), height=height, margin=dict(l=40, r=20, t=50, b=40),
                      legend=dict(orientation="h", y=-0.2))
    return fig


def class_distribution_chart(dist: pd.DataFrame):
    import plotly.express as px
    fig = px.bar(dist, x="class_name", y="count", color="class_name", color_discrete_map=CLASS_HEX, text="count")
    fig.update_layout(showlegend=False)
    return _style(fig, "Class distribution")


def over_time_chart(df: pd.DataFrame, x: str, title: str):
    import plotly.express as px
    fig = px.line(df, x=x, y="count", color="class_name", markers=True, color_discrete_map=CLASS_HEX)
    return _style(fig, title)


def confidence_chart(hist: pd.DataFrame):
    import plotly.express as px
    fig = px.bar(hist, x="confidence_bin", y="count")
    return _style(fig, "Confidence distribution")


def fps_latency_chart(fm: pd.DataFrame):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Processing FPS", "Latency (ms)"))
    fig.add_trace(go.Scatter(x=fm["frame_number"], y=fm["fps"], mode="lines", name="FPS"), row=1, col=1)
    fig.add_trace(go.Scatter(x=fm["frame_number"], y=fm["latency_ms"], mode="lines", name="Latency"), row=1, col=2)
    fig.update_xaxes(title_text="frame")
    return _style(fig, "Processing performance")


def track_timeline_chart(tracks: pd.DataFrame):
    import plotly.graph_objects as go
    fig = go.Figure()
    for _, r in tracks.iterrows():
        fig.add_trace(go.Bar(y=[f"ID {int(r.track_id)} ({r.class_name})"], x=[r.span_frames], base=[r.first_frame],
                             orientation="h", marker_color=CLASS_HEX.get(r.class_name, "#3b82f6"),
                             showlegend=False,
                             hovertemplate=f"frames {int(r.first_frame)}-{int(r.last_frame)}<br>"
                                           f"detections {int(r.detections)}<br>missing {int(r.missing_frames)}<extra></extra>"))
    fig.update_xaxes(title_text="frame number")
    return _style(fig, "Track lifetimes (first to last detected frame)", height=max(300, 28 * len(tracks) + 120))


def trajectories_chart(paths: pd.DataFrame, frame_size: Optional[Tuple[int, int]] = None):
    import plotly.express as px
    paths = paths.copy()
    paths["track"] = "ID " + paths["track_id"].astype(str)
    fig = px.line(paths, x="cx", y="cy", color="track", markers=True, hover_data=["frame_number", "class_name"])
    fig.update_yaxes(autorange="reversed", title_text="y (pixels)")
    fig.update_xaxes(title_text="x (pixels)")
    if frame_size:
        fig.update_xaxes(range=[0, frame_size[0]])
        fig.update_yaxes(range=[frame_size[1], 0])
    return _style(fig, "Object trajectories (box centres)", height=420)


def training_curves_chart(results_df: pd.DataFrame):
    import plotly.graph_objects as go
    fig = go.Figure()
    for col in results_df.columns:
        if col.strip() == "epoch":
            continue
        if any(k in col for k in ("mAP50", "precision", "recall")):
            fig.add_trace(go.Scatter(x=results_df["epoch"], y=results_df[col], mode="lines+markers", name=col.strip()))
    return _style(fig, "Validation metrics per epoch (from results.csv)", height=380)

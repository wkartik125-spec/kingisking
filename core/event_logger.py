"""SQLite event logging, querying, export and deletion. All data stays local."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

EVENT_COLUMNS = ["id", "session_id", "timestamp", "source_name", "frame_number", "class_id",
                 "class_name", "raw_class_name", "confidence", "x1", "y1", "x2", "y2", "frame_width",
                 "frame_height", "track_id"]


def now_iso() -> str:
    return datetime.now().isoformat(timespec="milliseconds")


@dataclass
class EventFilters:
    session_id: Optional[int] = None
    class_names: Optional[Sequence[str]] = None
    date_from: Optional[str] = None      # 'YYYY-MM-DD' or full ISO
    date_to: Optional[str] = None        # inclusive day
    source_search: Optional[str] = None
    track_id: Optional[int] = None
    min_confidence: Optional[float] = None
    limit: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {k: (list(v) if isinstance(v, (list, tuple)) else v)
                for k, v in self.__dict__.items() if v is not None}


def _where(f: Optional[EventFilters]):
    clauses, params = [], []
    if f is None:
        return "", params
    if f.session_id is not None:
        clauses.append("session_id = ?"); params.append(f.session_id)
    if f.class_names:
        clauses.append(f"class_name IN ({','.join('?' * len(f.class_names))})"); params += list(f.class_names)
    if f.date_from:
        clauses.append("timestamp >= ?"); params.append(f.date_from)
    if f.date_to:
        end = f.date_to if len(f.date_to) > 10 else f.date_to + "T23:59:59.999"
        clauses.append("timestamp <= ?"); params.append(end)
    if f.source_search:
        # Escape LIKE wildcards: without this, '_' or '%' typed in the search box widens the
        # match, and the same filter drives delete_events - a stray '%' would match every row.
        esc = f.source_search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        clauses.append("source_name LIKE ? ESCAPE '\\'"); params.append(f"%{esc}%")
    if f.track_id is not None:
        clauses.append("track_id = ?"); params.append(f.track_id)
    if f.min_confidence is not None:
        clauses.append("confidence >= ?"); params.append(f.min_confidence)
    return (" WHERE " + " AND ".join(clauses)) if clauses else "", params


class EventLogger:
    def __init__(self, db):
        self.db = db

    # ---- sessions ------------------------------------------------------------
    def start_session(self, source_type: str, source_name: str, model_path: Optional[str] = None,
                      conf_threshold: Optional[float] = None, notes: Optional[str] = None) -> int:
        return self.db.execute(
            "INSERT INTO sessions(source_type, source_name, started_at, status, model_path, conf_threshold, notes) "
            "VALUES(?,?,?,?,?,?,?)",
            (source_type, source_name, now_iso(), "running", model_path, conf_threshold, notes))

    def end_session(self, session_id: int, status: str, frames_processed: int = 0,
                    total_detections: int = 0, avg_fps: Optional[float] = None,
                    avg_latency_ms: Optional[float] = None, output_video: Optional[str] = None,
                    notes: Optional[str] = None) -> None:
        self.db.execute(
            "UPDATE sessions SET ended_at=?, status=?, frames_processed=?, total_detections=?, avg_fps=?, "
            "avg_latency_ms=?, output_video=?, notes=COALESCE(?, notes) WHERE id=?",
            (now_iso(), status, frames_processed, total_detections, avg_fps, avg_latency_ms,
             output_video, notes, session_id))

    def list_sessions(self) -> pd.DataFrame:
        return pd.DataFrame(self.db.query("SELECT * FROM sessions ORDER BY id DESC"))

    # ---- logging ----------------------------------------------------------------
    def log_frame(self, session_id: int, source_name: str, frame_number: int, detections: Sequence[Any],
                  frame_size: Optional[tuple] = None, latency_ms: Optional[float] = None,
                  fps: Optional[float] = None, log_metrics: bool = True) -> int:
        """Store one frame's detections (and optionally its timing). Returns events stored."""
        ts = now_iso()
        w, h = (frame_size or (None, None))
        rows = [(session_id, ts, source_name, int(frame_number), d.class_id, d.class_name,
                 getattr(d, "raw_class_name", None) or d.class_name, float(d.confidence),
                 float(d.bbox[0]), float(d.bbox[1]), float(d.bbox[2]), float(d.bbox[3]), w, h, d.track_id)
                for d in detections]
        with self.db.connect() as conn:
            if rows:
                conn.executemany(
                    "INSERT INTO events(session_id, timestamp, source_name, frame_number, class_id, class_name, "
                    "raw_class_name, confidence, x1, y1, x2, y2, frame_width, frame_height, track_id) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
            if log_metrics and latency_ms is not None:
                conn.execute(
                    "INSERT INTO frame_metrics(session_id, frame_number, timestamp, latency_ms, fps, detections) "
                    "VALUES(?,?,?,?,?,?)", (session_id, int(frame_number), ts, float(latency_ms), fps, len(rows)))
        return len(rows)

    # ---- queries ------------------------------------------------------------------
    def get_events(self, filters: Optional[EventFilters] = None) -> pd.DataFrame:
        where, params = _where(filters)
        sql = f"SELECT {', '.join(EVENT_COLUMNS)} FROM events{where} ORDER BY id DESC"
        if filters and filters.limit:
            sql += f" LIMIT {int(filters.limit)}"
        rows = self.db.query(sql, params)
        return pd.DataFrame(rows, columns=EVENT_COLUMNS)

    def get_frame_metrics(self, session_id: Optional[int] = None) -> pd.DataFrame:
        cols = ["id", "session_id", "frame_number", "timestamp", "latency_ms", "fps", "detections"]
        if session_id is None:
            rows = self.db.query("SELECT * FROM frame_metrics ORDER BY id")
        else:
            rows = self.db.query("SELECT * FROM frame_metrics WHERE session_id=? ORDER BY id", (session_id,))
        return pd.DataFrame(rows, columns=cols)

    def count_events(self, filters: Optional[EventFilters] = None) -> Dict[str, Any]:
        """Totals for a filter, counted in SQL.

        Fetching rows and counting them in pandas silently under-reports the moment the
        row limit bites: a dashboard asking for 20,000 rows reported 20,000 detections
        when the real figure was 50,338.
        """
        where, params = _where(filters)
        total = int(self.db.scalar(f"SELECT COUNT(*) FROM events{where}", params, default=0) or 0)
        n_sessions = int(self.db.scalar(
            f"SELECT COUNT(DISTINCT session_id) FROM events{where}", params, default=0) or 0)
        rows = self.db.query(
            f"SELECT class_name, COUNT(*) AS n FROM events{where} GROUP BY class_name", params)
        return {"detections": total, "sessions": n_sessions,
                "per_class": {r["class_name"]: int(r["n"]) for r in rows}}

    def counts(self) -> Dict[str, Any]:
        per_class = {r["class_name"]: r["n"] for r in
                     self.db.query("SELECT class_name, COUNT(*) AS n FROM events GROUP BY class_name")}
        return {"sessions": int(self.db.scalar("SELECT COUNT(*) FROM sessions", default=0)),
                "detections": int(self.db.scalar("SELECT COUNT(*) FROM events", default=0)),
                "per_class": per_class}

    # ---- export --------------------------------------------------------------------
    def export_csv(self, path: Path | str, filters: Optional[EventFilters] = None) -> int:
        df = self.get_events(filters)
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        return len(df)

    def export_json(self, path: Path | str, filters: Optional[EventFilters] = None,
                    extra: Optional[Dict[str, Any]] = None) -> int:
        df = self.get_events(filters)
        payload = {"exported_at": now_iso(),
                   "disclaimer": "AI-generated detections are predictions and require human verification.",
                   "filters": filters.to_dict() if filters else {},
                   "count": len(df),
                   "events": json.loads(df.to_json(orient="records"))}
        if extra:
            payload.update(extra)
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return len(df)

    # ---- deletion / retention ------------------------------------------------------
    def delete_session(self, session_id: int) -> None:
        self.db.execute("DELETE FROM sessions WHERE id=?", (session_id,))   # cascades to events/metrics

    def delete_all(self) -> None:
        for table in ("events", "frame_metrics", "sessions"):
            self.db.execute(f"DELETE FROM {table}")

    def delete_events(self, filters: EventFilters) -> int:
        where, params = _where(filters)
        before = self.db.scalar("SELECT COUNT(*) FROM events" + where, params, default=0)
        self.db.execute("DELETE FROM events" + where, params)
        return int(before)

    def prune_older_than(self, days: int) -> int:
        """Retention: remove sessions (and their events) that started more than `days` ago."""
        if days <= 0:
            return 0
        cutoff = (datetime.now() - timedelta(days=days)).isoformat(timespec="milliseconds")
        n = int(self.db.scalar("SELECT COUNT(*) FROM sessions WHERE started_at < ?", (cutoff,), default=0))
        self.db.execute("DELETE FROM sessions WHERE started_at < ?", (cutoff,))
        return n

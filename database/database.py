"""Thin wrapper around Python's built-in sqlite3 (no extra package needed).

A new short-lived connection is opened for each operation. That makes the
class safe to use from the camera / video worker threads and the Streamlit UI
at the same time.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


class Database:
    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30)
        try:
            conn.row_factory = sqlite3.Row
            # sqlite3.connect is lazy; this PRAGMA is the first statement to touch the file,
            # so a corrupt or unreadable DB raises HERE. It must sit inside the try, or the
            # connection and its OS file handle leak on every retry.
            conn.execute("PRAGMA foreign_keys = ON")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self) -> None:
        sql = SCHEMA_PATH.read_text(encoding="utf-8")
        with self.connect() as conn:
            conn.executescript(sql)
            # migration for databases created by an older version of the app
            cols = [r["name"] for r in conn.execute("PRAGMA table_info(events)").fetchall()]
            if "raw_class_name" not in cols:
                conn.execute("ALTER TABLE events ADD COLUMN raw_class_name TEXT")

    # ---- generic helpers -------------------------------------------------
    def execute(self, sql: str, params: Sequence[Any] = ()) -> int:
        with self.connect() as conn:
            cur = conn.execute(sql, params)
            return cur.lastrowid or 0

    def executemany(self, sql: str, rows: Iterable[Sequence[Any]]) -> None:
        with self.connect() as conn:
            conn.executemany(sql, list(rows))

    def query(self, sql: str, params: Sequence[Any] = ()) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def scalar(self, sql: str, params: Sequence[Any] = (), default: Any = None) -> Any:
        with self.connect() as conn:
            row = conn.execute(sql, params).fetchone()
            return row[0] if row and row[0] is not None else default

    def table_names(self) -> List[str]:
        rows = self.query("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
        return sorted(r["name"] for r in rows)

    # ---- settings --------------------------------------------------------
    def get_all_settings(self) -> Dict[str, str]:
        return {r["key"]: r["value"] for r in self.query("SELECT key, value FROM settings")}

    def set_setting(self, key: str, value: str) -> None:
        self.execute(
            "INSERT INTO settings(key, value, updated_at) VALUES(?, ?, datetime('now')) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=datetime('now')",
            (key, value))

    def delete_all_settings(self) -> None:
        self.execute("DELETE FROM settings")

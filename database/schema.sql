-- Local SQLite schema for EYES OF THE DEVIL. No cloud database is used.
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- One row per recorded-video run or live-camera session (also the processing history).
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_type TEXT NOT NULL,            -- 'video' | 'camera'
    source_name TEXT NOT NULL,            -- video filename or 'camera:<index>'
    started_at TEXT NOT NULL,
    ended_at TEXT,
    status TEXT NOT NULL DEFAULT 'running', -- running | finished | stopped | error
    model_path TEXT,
    conf_threshold REAL,
    frames_processed INTEGER DEFAULT 0,
    total_detections INTEGER DEFAULT 0,
    avg_fps REAL,
    avg_latency_ms REAL,
    output_video TEXT,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    timestamp TEXT NOT NULL,
    source_name TEXT NOT NULL,
    frame_number INTEGER NOT NULL,
    class_id INTEGER NOT NULL,
    class_name TEXT NOT NULL,
    raw_class_name TEXT,                  -- label predicted by the model before any smoothing
    confidence REAL NOT NULL,
    x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL,
    frame_width INTEGER, frame_height INTEGER,
    track_id INTEGER
);
CREATE INDEX IF NOT EXISTS idx_events_session ON events(session_id);
-- Queries filter and group on class_name, never class_id, so the old index was never used.
-- It needs a new name: CREATE INDEX IF NOT EXISTS on the old name is a silent no-op.
DROP INDEX IF EXISTS idx_events_class;
CREATE INDEX IF NOT EXISTS idx_events_class_name ON events(class_name);
CREATE INDEX IF NOT EXISTS idx_events_track ON events(session_id, track_id);
CREATE INDEX IF NOT EXISTS idx_events_time ON events(timestamp);

CREATE TABLE IF NOT EXISTS frame_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    frame_number INTEGER NOT NULL,
    timestamp TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    fps REAL,
    detections INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_fm_session ON frame_metrics(session_id);

CREATE TABLE IF NOT EXISTS dataset_reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_path TEXT NOT NULL,
    created_at TEXT NOT NULL,
    image_count INTEGER,
    issues_count INTEGER,
    report_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_path TEXT NOT NULL,
    loaded_at TEXT NOT NULL,
    device TEXT,
    class_names_json TEXT,
    valid INTEGER NOT NULL,
    message TEXT
);

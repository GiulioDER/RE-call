"""Schema definitions and persisted metadata keys for the SQLite store."""

SCHEMA_VERSION = "1"
#: How long a connection waits for another's SQLite lock before "database is locked".
_BUSY_TIMEOUT_S = 30.0
#: The `meta` key set once the file holds no free page left over from before `secure_delete`.
_FREE_PAGES_ZEROED = "free_pages_zeroed"
#: The corpus version of a source deletion that can invalidate a pending fit.
_LAST_SOURCE_DELETION = "last_source_deletion"

LITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS pruned_supersession_holds (
    source TEXT NOT NULL,
    file TEXT NOT NULL,
    policy_digest TEXT NOT NULL,
    targets TEXT NOT NULL,
    PRIMARY KEY (source, file, policy_digest)
);
CREATE INDEX IF NOT EXISTS pruned_supersession_holds_file ON pruned_supersession_holds(file);
CREATE TABLE IF NOT EXISTS chunks (
    -- AUTOINCREMENT so a deleted row's rowid is never handed to a new row: the
    -- keyword leg joins FTS rowids to rows cached under an earlier read.
    rowid INTEGER PRIMARY KEY AUTOINCREMENT,
    id TEXT NOT NULL UNIQUE,
    source TEXT NOT NULL,
    text TEXT NOT NULL,
    metadata TEXT NOT NULL,
    embedding BLOB NOT NULL,
    indexed_at TEXT NOT NULL,
    first_indexed_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_source ON chunks(source);
CREATE INDEX IF NOT EXISTS chunks_project_file
    ON chunks(json_extract(metadata, '$.project'), json_extract(metadata, '$.file'));
CREATE TABLE IF NOT EXISTS calibrations (
    rowid INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    payload TEXT NOT NULL
);
-- Every trusted search looks up the fit in force; read backwards, this index
-- answers ORDER BY created_at DESC, rowid DESC LIMIT 1 with one row, not a sort.
CREATE INDEX IF NOT EXISTS calibrations_latest ON calibrations(created_at);
-- What a fit was measured on, kept so a changed corpus can re-verify its threshold
-- without embedding anything (`recall.lite.calibration.carry_forward`): the labelled
-- questions, their vectors (float32, one row per question, in order) and the corpus
-- by source. A file written before this table existed simply has no row, and its
-- calibration is refitted on the next change, as it always was.
CREATE TABLE IF NOT EXISTS calibration_evidence (
    calibration_id TEXT PRIMARY KEY,
    queries TEXT NOT NULL,
    vectors BLOB NOT NULL,
    sources TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_events (
    event_id TEXT PRIMARY KEY,
    event_type TEXT NOT NULL,
    actor TEXT NOT NULL,
    generation_id TEXT,
    source_uri TEXT,
    payload TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS audit_events_lookup ON audit_events(event_type, created_at);
CREATE INDEX IF NOT EXISTS audit_events_source ON audit_events(source_uri, event_type);
CREATE INDEX IF NOT EXISTS audit_events_supersession_latest
    ON audit_events(
        json_extract(CASE WHEN json_valid(payload) THEN payload ELSE '{}' END, '$.scope'),
        source_uri, created_at DESC
    )
    WHERE event_type IN ('supersession_forgotten', 'supersession_withdrawn')
      AND json_valid(payload);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text, content='chunks', content_rowid='rowid', tokenize='porter unicode61'
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vocab USING fts5vocab(chunks_fts, 'instance');
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text) VALUES (new.rowid, new.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.rowid, old.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.rowid, old.text);
    INSERT INTO chunks_fts(rowid, text) VALUES (new.rowid, new.text);
END;
"""

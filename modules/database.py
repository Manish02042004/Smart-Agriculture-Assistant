"""
database.py - the website's own database (SQLite).

Everything the website remembers about a user - the login account, the farm
profile and the saved crop/disease results - is kept in ONE SQLite database
file that belongs to the website:

    data/agriculture.db

SQLite is a real SQL database, but it needs no server, no sign-up and no
internet: the whole database is a single file that the Flask app opens
directly. That keeps the project easy to run and easy to explain, while still
being a proper database instead of loose text files.

Tables
    accounts     one row per login account (the local / demo accounts)
    profiles     one row per user, holding the farm details as JSON text
    predictions  one row per saved crop or disease result
"""

import sqlite3
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DB_FILE = ROOT / "data" / "agriculture.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts (
    uid           TEXT PRIMARY KEY,
    email         TEXT NOT NULL UNIQUE,
    name          TEXT,
    password_hash TEXT NOT NULL,
    mode          TEXT NOT NULL DEFAULT 'demo',
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS profiles (
    uid        TEXT PRIMARY KEY,
    profile    TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS predictions (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    uid        TEXT NOT NULL,
    kind       TEXT NOT NULL,
    title      TEXT,
    summary    TEXT,
    payload    TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_predictions_uid  ON predictions (uid);
CREATE INDEX IF NOT EXISTS idx_predictions_kind ON predictions (uid, kind);
"""


def get_connection() -> sqlite3.Connection:
    """Open the database file, creating the file and tables if needed."""
    DB_FILE.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_FILE)
    connection.row_factory = sqlite3.Row
    connection.executescript(SCHEMA)
    return connection


@contextmanager
def connect():
    """
    Open the database, hand it over, then commit and close it.

    Used as:  with database.connect() as connection: ...
    If the block raises, the changes are not committed (the connection is
    simply closed).
    """
    connection = get_connection()
    try:
        yield connection
        connection.commit()
    finally:
        connection.close()

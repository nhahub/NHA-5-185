"""
Darra AI -- the database (SQLite).

One file, created on first start. Path: env DARRA_DB, default <project>/darra.db.
(On Hugging Face the Dockerfile points it to /tmp/darra.db: the free disk is wiped on restart, see README.)

Tables
  users     id, username (unique, case-insensitive), password_hash, salt, created_at
  profiles  one row per user: the answers of the setup / My profile page
  months    one row per user and month ("YYYY-MM"): card bill, amount paid, payment status code
  sessions  sha256 of the login token, user, expiry  (the token itself is never stored)
"""
from __future__ import annotations

import os
import sqlite3
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.environ.get("DARRA_DB", os.path.join(ROOT, "darra.db"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password_hash TEXT NOT NULL,
    salt          TEXT NOT NULL,
    created_at    REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS profiles (
    user_id      INTEGER PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
    age          REAL NOT NULL,
    dependents   INTEGER NOT NULL DEFAULT 0,
    income       REAL NOT NULL,
    instalments  REAL NOT NULL DEFAULT 0,
    living       REAL NOT NULL DEFAULT 0,
    savings      REAL NOT NULL DEFAULT 0,
    late1        INTEGER NOT NULL DEFAULT 0,
    late2        INTEGER NOT NULL DEFAULT 0,
    late3        INTEGER NOT NULL DEFAULT 0,
    has_card     INTEGER NOT NULL DEFAULT 0,
    card_limit   REAL NOT NULL DEFAULT 0,
    updated_at   REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS months (
    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    month_key  TEXT NOT NULL,              -- "YYYY-MM"
    bill       REAL NOT NULL,
    paid       REAL NOT NULL,
    status     INTEGER NOT NULL,           -- payment status code the monthly model reads (-2 .. 3)
    updated_at REAL NOT NULL,
    PRIMARY KEY (user_id, month_key)
);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,
    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL
);
"""

_lock = threading.Lock()
_ready = set()


def connect(path: str | None = None) -> sqlite3.Connection:
    """A new connection (one per request); creates the file and the tables the first time."""
    path = path or DB_PATH
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    con = sqlite3.connect(path, timeout=10)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(SCHEMA)                 # cheap (IF NOT EXISTS); also recreates the tables if the file was deleted
    if path not in _ready:
        with _lock:
            con.execute("PRAGMA journal_mode = WAL")
            _ready.add(path)
    return con


def now() -> float:
    return time.time()

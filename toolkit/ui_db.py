"""Connections to the UI's sqlite database."""

import sqlite3


def connect_ui_db(path: str, timeout: float = 30.0) -> sqlite3.Connection:
    conn = sqlite3.connect(path, timeout=timeout)
    conn.isolation_level = None  # Enable autocommit mode
    # a commit holds the write lock through its disk flush, which can take seconds during a
    # checkpoint save. WAL stays consistent without that flush, other journal modes need it
    if conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal":
        conn.execute("PRAGMA synchronous = NORMAL")
    return conn

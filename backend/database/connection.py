import os
import sqlite3
from contextlib import contextmanager

from backend.config import DB_PATH


def _connect(db_path):

    os.makedirs(os.path.dirname(db_path), exist_ok=True)

    conn = sqlite3.connect(db_path)

    conn.row_factory = sqlite3.Row

    # Foreign keys are OFF by default in SQLite - must be enabled
    # per connection for CASCADE deletes and FK constraints to work.
    conn.execute("PRAGMA foreign_keys = ON")

    # WAL mode lets Streamlit's reruns read while a write is in
    # flight instead of hitting "database is locked".
    conn.execute("PRAGMA journal_mode = WAL")

    return conn


@contextmanager
def get_connection(db_path=None):
    """
    Yields a sqlite3 connection inside a transaction. Commits on
    success, rolls back and re-raises on any exception - so a
    failure partway through a multi-table write (e.g. question +
    sources + answer) never leaves the database half-written.
    """

    conn = _connect(db_path or DB_PATH)

    try:

        yield conn

        conn.commit()

    except Exception:

        conn.rollback()

        raise

    finally:

        conn.close()

from datetime import datetime, timezone

from backend.config import PROJECT_NAME, PROJECT_DESCRIPTION, PROJECT_VERSION
from backend.database.connection import get_connection
from backend.database.models import SCHEMA_STATEMENTS


def _now():
    return datetime.now(timezone.utc).isoformat()


# Columns added after a table first shipped. CREATE TABLE IF NOT EXISTS
# does not alter an existing table, so databases created before a column
# existed need an explicit ALTER. Nothing is dropped or rewritten.
ADDED_COLUMNS = [
    ("conversation_sessions", "archived_at", "TEXT"),
    ("questions", "archived_at", "TEXT"),
]


def _add_missing_columns(conn):

    for table, column, column_type in ADDED_COLUMNS:

        existing = {
            row["name"]
            for row in conn.execute(f"PRAGMA table_info({table})")
        }

        if column not in existing:
            conn.execute(
                f"ALTER TABLE {table} ADD COLUMN {column} {column_type}"
            )


def init_db(db_path=None):
    """
    Creates every table if it does not already exist, adds any columns
    introduced after a table was first created, and seeds the
    project_info singleton row on first run. Safe to call on every
    app startup. Never drops or deletes existing rows.
    """

    with get_connection(db_path) as conn:

        for statement in SCHEMA_STATEMENTS:
            conn.execute(statement)

        _add_missing_columns(conn)

        existing = conn.execute(
            "SELECT id FROM project_info LIMIT 1"
        ).fetchone()

        if existing is None:

            now = _now()

            conn.execute(
                """
                INSERT INTO project_info (
                    project_name, project_description, project_version,
                    project_status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    PROJECT_NAME,
                    PROJECT_DESCRIPTION,
                    PROJECT_VERSION,
                    "active",
                    now,
                    now
                )
            )

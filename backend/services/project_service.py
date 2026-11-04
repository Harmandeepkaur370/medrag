from datetime import datetime, timezone

from backend.database.connection import get_connection
from backend.database import repositories as repo


def _now():
    return datetime.now(timezone.utc).isoformat()


def get_project_info(db_path=None):

    with get_connection(db_path) as conn:
        return repo.get_project_info(conn)


def update_project_info(updates, db_path=None):
    """`updates` may contain any of: project_name, project_description,
    project_version, project_status."""

    allowed = {
        "project_name", "project_description",
        "project_version", "project_status"
    }

    filtered = {k: v for k, v in updates.items() if k in allowed}

    with get_connection(db_path) as conn:
        return repo.update_project_info(conn, filtered, _now())

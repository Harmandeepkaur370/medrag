import uuid
from datetime import datetime, timezone

from backend.database.connection import get_connection
from backend.database import repositories as repo


def _now():
    return datetime.now(timezone.utc).isoformat()


def create_session(db_path=None):
    """Creates a new session with a fresh uuid4 identifier. This
    identifier is what the caller (e.g. Streamlit, via
    st.session_state) should hold onto for the rest of the browser
    session - it is NOT a secure/authenticated identity, just a
    grouping key for one person's run of the app."""

    session_identifier = str(uuid.uuid4())

    now = _now()

    with get_connection(db_path) as conn:

        session_id = repo.insert_session(conn, session_identifier, now)

        return {
            "id": session_id,
            "session_identifier": session_identifier,
            "started_at": now,
            "last_activity": now,
            "message_count": 0,
            "status": "active"
        }


def get_or_create_session(session_identifier, db_path=None):

    with get_connection(db_path) as conn:

        existing = repo.get_session_by_identifier(
            conn, session_identifier
        )

        if existing:
            return existing

        now = _now()

        session_id = repo.insert_session(conn, session_identifier, now)

        return {
            "id": session_id,
            "session_identifier": session_identifier,
            "started_at": now,
            "last_activity": now,
            "message_count": 0,
            "status": "active"
        }


def touch_session(session_id, db_path=None):

    with get_connection(db_path) as conn:
        repo.touch_session(conn, session_id, _now())


def list_sessions(limit=50, db_path=None):

    with get_connection(db_path) as conn:
        return repo.list_sessions(conn, limit)


def archive_session(session_id, db_path=None):
    """Hides a session from listings. Nothing is removed: its
    questions, answers, sources, and metrics stay in the database."""

    with get_connection(db_path) as conn:
        repo.archive_session(conn, session_id, _now())

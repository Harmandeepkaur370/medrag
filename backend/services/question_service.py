from datetime import datetime, timezone

from backend.database.connection import get_connection
from backend.database import repositories as repo
from backend.exceptions import ValidationError, NotFoundError


def _now():
    return datetime.now(timezone.utc).isoformat()


def _normalize(text):

    return " ".join(text.strip().lower().split())


def save_question(session_id, question_text, db_path=None):

    if question_text is None or not question_text.strip():
        raise ValidationError("Question text must not be empty.")

    cleaned = question_text.strip()

    with get_connection(db_path) as conn:

        question_id = repo.insert_question(
            conn, session_id, cleaned, _normalize(cleaned), _now()
        )

        repo.touch_session(conn, session_id, _now())

        return repo.get_question(conn, question_id)


def update_status(question_id, status, db_path=None):

    with get_connection(db_path) as conn:
        repo.update_question_status(conn, question_id, status)


def get_question(question_id, db_path=None):

    with get_connection(db_path) as conn:

        question = repo.get_question(conn, question_id)

        if question is None:
            raise NotFoundError(f"No question with id {question_id}")

        return question


def get_history(session_id, limit=100, db_path=None):

    with get_connection(db_path) as conn:
        return repo.list_questions_by_session(conn, session_id, limit)


def search_questions(search_term, limit=50, db_path=None):

    if not search_term or not search_term.strip():
        return []

    with get_connection(db_path) as conn:
        return repo.search_questions(conn, search_term.strip(), limit)


def list_recent(limit=50, db_path=None):

    with get_connection(db_path) as conn:
        return repo.list_recent_questions(conn, limit)


def archive_question(question_id, db_path=None):
    """Hides a question from history and search. The row, its answer,
    sources, and metrics are kept, and it still counts in analytics."""

    with get_connection(db_path) as conn:
        repo.archive_question(conn, question_id, _now())

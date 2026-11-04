from datetime import datetime, timezone

from backend.database.connection import get_connection
from backend.database import repositories as repo


def _now():
    return datetime.now(timezone.utc).isoformat()


def save_answer(
    question_id,
    answer_text,
    response_status,
    model_name,
    generation_time,
    prompt_version="v1",
    db_path=None
):
    """`response_status` should be one of: 'success', 'error',
    'no_evidence'. A failed generation is still recorded (with
    answer_text=None) so it's visible for debugging - this table
    never claims a stored answer is medically verified, it only
    records what the model actually returned."""

    with get_connection(db_path) as conn:

        repo.insert_answer(
            conn, question_id, answer_text, response_status,
            model_name, prompt_version, generation_time, _now()
        )

        return repo.get_answer_by_question(conn, question_id)


def get_answer(question_id, db_path=None):

    with get_connection(db_path) as conn:
        return repo.get_answer_by_question(conn, question_id)


def get_question_answer_record(question_id, db_path=None):
    """Returns the question, its answer, and its retrieved sources
    together - the full record for one exchange."""

    with get_connection(db_path) as conn:

        question = repo.get_question(conn, question_id)
        answer = repo.get_answer_by_question(conn, question_id)
        sources = repo.get_sources_by_question(conn, question_id)

        return {
            "question": question,
            "answer": answer,
            "sources": sources
        }

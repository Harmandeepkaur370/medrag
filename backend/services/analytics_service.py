from backend.database.connection import get_connection
from backend.database import repositories as repo


def get_dashboard_overview(db_path=None):
    """Every number here is a live aggregate from the database -
    nothing here is hardcoded or estimated."""

    with get_connection(db_path) as conn:

        total_questions = repo.count_rows(conn, "questions")
        total_sessions = repo.count_rows(conn, "conversation_sessions")
        total_answers = repo.count_rows(conn, "generated_answers")
        total_documents = repo.count_documents(conn)

        avg_response_time = repo.average_response_time(conn)
        avg_retrieval_time = repo.average_retrieval_time(conn)

        answers_by_status = repo.count_answers_by_status(conn)

        latest_config = repo.get_latest_configuration(conn)
        latest_evaluation = repo.get_latest_evaluation_result(conn)

        return {
            "total_questions": total_questions,
            "total_sessions": total_sessions,
            "total_answers": total_answers,
            "total_documents": total_documents,
            "average_response_time": avg_response_time,
            "average_retrieval_time": avg_retrieval_time,
            "successful_answers": answers_by_status.get("success", 0),
            "failed_answers": (
                answers_by_status.get("error", 0)
                + answers_by_status.get("no_evidence", 0)
            ),
            "current_configuration": latest_config,
            "latest_evaluation": latest_evaluation
        }


def get_questions_per_day(limit_days=14, db_path=None):

    with get_connection(db_path) as conn:
        return repo.questions_per_day(conn, limit_days)


def get_most_frequent_questions(limit=10, db_path=None):
    """Aggregated by question text only, with no session/user
    identity attached - see repositories.most_frequent_questions
    for the privacy rationale."""

    with get_connection(db_path) as conn:
        return repo.most_frequent_questions(conn, limit)


def get_error_summary(limit=50, db_path=None):

    with get_connection(db_path) as conn:
        return repo.list_error_logs(conn, limit)

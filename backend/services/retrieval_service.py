from datetime import datetime, timezone

from backend.database.connection import get_connection
from backend.database import repositories as repo


def _now():
    return datetime.now(timezone.utc).isoformat()


def save_sources(question_id, retrieved_results, db_path=None):
    """`retrieved_results` is the actual list returned by
    rag.retrieve_documents(): [{"score", "index", "document"}, ...].
    Ranks are assigned by list order (already FAISS's own ranking -
    not re-sorted or re-derived)."""

    sources = []

    for rank, result in enumerate(retrieved_results, start=1):

        document = result.get("document", {})

        sources.append({
            "document_id": result.get("index"),
            "retrieval_rank": rank,
            "similarity_score": float(result.get("score", 0.0)),
            "source_name": document.get("document_source"),
            "source_url": document.get("document_url")
        })

    with get_connection(db_path) as conn:

        if sources:
            repo.insert_sources(conn, question_id, sources, _now())

        return repo.get_sources_by_question(conn, question_id)


def get_sources(question_id, db_path=None):

    with get_connection(db_path) as conn:
        return repo.get_sources_by_question(conn, question_id)

from datetime import datetime, timezone

from backend.database.connection import get_connection
from backend.database import repositories as repo


def _now():
    return datetime.now(timezone.utc).isoformat()


def get_configuration(db_path=None):

    with get_connection(db_path) as conn:
        return repo.get_latest_configuration(conn)


def refresh_configuration(
    embedding_model,
    llm_provider,
    llm_model,
    vector_database,
    top_k,
    document_count,
    index_path,
    similarity_threshold=None,
    db_path=None
):
    """
    Records a new configuration snapshot. Every value here must come
    from something actually detected at runtime (e.g. index.ntotal,
    index.__class__.__name__) or from the constants the RAG pipeline
    is actually using - never a guessed/hardcoded number. Inserts a
    new row rather than updating in place, so configuration drift
    over time is visible.
    """

    config = {
        "embedding_model": embedding_model,
        "llm_provider": llm_provider,
        "llm_model": llm_model,
        "vector_database": vector_database,
        "top_k": top_k,
        "similarity_threshold": similarity_threshold,
        "document_count": document_count,
        "index_path": index_path
    }

    with get_connection(db_path) as conn:
        repo.insert_configuration(conn, config, _now())
        return repo.get_latest_configuration(conn)

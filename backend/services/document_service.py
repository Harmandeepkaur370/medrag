import hashlib
import json
from datetime import datetime, timezone

from backend.config import DOCUMENTS_JSON_PATH
from backend.database.connection import get_connection
from backend.database import repositories as repo
from backend.logger import get_logger

logger = get_logger(__name__)


def _now():
    return datetime.now(timezone.utc).isoformat()


def _hash_text(text):

    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def import_documents(
    documents_json_path=None, db_path=None, batch_size=2000
):
    """
    Bulk-imports metadata (not the FAISS vectors themselves) from the
    project's documents.json into medical_documents. Uses each
    record's real `chunk_id` as the primary key - that field already
    equals its position in the FAISS index, so retrieved_sources can
    reference it directly without inventing a new identifier scheme.

    Safe to re-run: uses INSERT OR REPLACE keyed on that same id.
    """

    path = documents_json_path or DOCUMENTS_JSON_PATH

    with open(path, "r", encoding="utf-8") as f:
        documents = json.load(f)

    now = _now()

    rows = []

    for doc in documents:

        text = doc.get("text", "")

        rows.append((
            doc.get("chunk_id"),
            doc.get("document_id"),
            doc.get("chunk_number"),
            doc.get("question", ""),
            text,
            doc.get("category"),
            doc.get("question_type"),
            doc.get("question_focus"),
            doc.get("document_source"),
            doc.get("document_url"),
            _hash_text(text),
            now
        ))

    imported = 0

    with get_connection(db_path) as conn:

        for i in range(0, len(rows), batch_size):

            batch = rows[i:i + batch_size]

            repo.insert_documents_bulk(conn, batch)

            imported += len(batch)

    logger.info(f"Imported {imported} document records from {path}")

    return imported


def count_documents(db_path=None):

    with get_connection(db_path) as conn:
        return repo.count_documents(conn)


def get_document(document_id, db_path=None):

    with get_connection(db_path) as conn:
        return repo.get_document_by_id(conn, document_id)


def search_documents(search_term, limit=50, db_path=None):

    if not search_term or not search_term.strip():
        return []

    with get_connection(db_path) as conn:
        return repo.search_documents(conn, search_term.strip(), limit)


def find_duplicates(document_id, db_path=None):
    """Returns the ids of other documents sharing the same text hash
    as `document_id` (excluding itself)."""

    with get_connection(db_path) as conn:

        document = repo.get_document_by_id(conn, document_id)

        if not document or not document.get("document_hash"):
            return []

        matches = repo.find_duplicate_hashes(
            conn, document["document_hash"]
        )

        return [m for m in matches if m != document_id]

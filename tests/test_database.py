import sqlite3

import pytest

from backend.database.connection import get_connection
from backend.database.migrations import init_db
from backend.database import repositories as repo


EXPECTED_TABLES = {
    "project_info", "system_configuration", "medical_documents",
    "conversation_sessions", "questions", "generated_answers",
    "retrieved_sources", "performance_metrics", "evaluation_results",
    "error_logs"
}


def test_init_db_creates_all_tables(db_path):

    with get_connection(db_path) as conn:

        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()

        table_names = {r["name"] for r in rows}

    assert EXPECTED_TABLES.issubset(table_names)


def test_init_db_is_idempotent(db_path):

    # Calling init_db a second time must not raise or duplicate the
    # seeded project_info row.
    init_db(db_path)
    init_db(db_path)

    with get_connection(db_path) as conn:

        count = conn.execute(
            "SELECT COUNT(*) AS n FROM project_info"
        ).fetchone()["n"]

    assert count == 1


def test_foreign_keys_enforced(db_path):

    with get_connection(db_path) as conn:

        with pytest.raises(sqlite3.IntegrityError):

            # session_id 9999 does not exist
            conn.execute(
                """
                INSERT INTO questions (
                    session_id, question_text, normalized_question,
                    question_length, status, created_at
                ) VALUES (9999, 'x', 'x', 1, 'received', '2026-01-01')
                """
            )


def test_archive_keeps_all_dependent_rows(db_path):

    with get_connection(db_path) as conn:

        session_id = repo.insert_session(conn, "sess-1", "2026-01-01")

        question_id = repo.insert_question(
            conn, session_id, "q", "q", "2026-01-01"
        )

        repo.insert_answer(
            conn, question_id, "a", "success", "model", "v1", 0.1,
            "2026-01-01"
        )

    with get_connection(db_path) as conn:

        repo.archive_session(conn, session_id, "2026-01-02")
        repo.archive_question(conn, question_id, "2026-01-02")

    with get_connection(db_path) as conn:

        session_row = conn.execute(
            "SELECT archived_at FROM conversation_sessions WHERE id = ?",
            (session_id,)
        ).fetchone()

        question_row = conn.execute(
            "SELECT archived_at FROM questions WHERE id = ?",
            (question_id,)
        ).fetchone()

        remaining_answers = conn.execute(
            "SELECT COUNT(*) AS n FROM generated_answers "
            "WHERE question_id = ?",
            (question_id,)
        ).fetchone()["n"]

    assert session_row["archived_at"] == "2026-01-02"
    assert question_row["archived_at"] == "2026-01-02"
    assert remaining_answers == 1


def test_init_db_migrates_old_schema_without_losing_rows(tmp_path):

    old_path = str(tmp_path / "old.db")

    # Simulate a database created before archived_at existed.
    import sqlite3
    raw = sqlite3.connect(old_path)
    raw.executescript("""
        CREATE TABLE conversation_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_identifier TEXT NOT NULL UNIQUE,
            started_at TEXT NOT NULL,
            last_activity TEXT NOT NULL,
            message_count INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'active'
        );
        CREATE TABLE questions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            question_text TEXT NOT NULL,
            normalized_question TEXT,
            question_length INTEGER,
            status TEXT NOT NULL DEFAULT 'received',
            created_at TEXT NOT NULL
        );
        INSERT INTO conversation_sessions
            (session_identifier, started_at, last_activity)
            VALUES ('old-sess', '2026-01-01', '2026-01-01');
        INSERT INTO questions
            (session_id, question_text, normalized_question,
             question_length, status, created_at)
            VALUES (1, 'old question', 'old question', 12,
                    'answered', '2026-01-01');
    """)
    raw.commit()
    raw.close()

    init_db(old_path)

    with get_connection(old_path) as conn:

        question = conn.execute(
            "SELECT question_text, archived_at FROM questions"
        ).fetchone()

    assert question["question_text"] == "old question"
    assert question["archived_at"] is None


def test_transaction_rolls_back_on_error(db_path):

    with pytest.raises(sqlite3.IntegrityError):

        with get_connection(db_path) as conn:

            session_id = repo.insert_session(conn, "sess-rollback", "2026-01-01")

            # This second insert with the same session_identifier
            # violates the UNIQUE constraint and should roll back
            # the whole transaction, including the first insert
            # above (since both are in the same get_connection block).
            repo.insert_session(conn, "sess-rollback", "2026-01-01")

    with get_connection(db_path) as conn:

        count = conn.execute(
            "SELECT COUNT(*) AS n FROM conversation_sessions "
            "WHERE session_identifier = 'sess-rollback'"
        ).fetchone()["n"]

    assert count == 0

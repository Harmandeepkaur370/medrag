"""
Low-level CRUD functions, one group per table. Every function takes an
open sqlite3 connection (`conn`) rather than opening its own - callers
(the service layer) control the transaction boundary, so a multi-table
write such as "question + sources + answer + metrics" commits or rolls
back as one unit via backend.database.connection.get_connection().
"""


# A question is shown in history and search only if neither it nor its
# session has been archived. Archived rows are kept in the database and
# still counted in analytics.
VISIBLE_QUESTION = (
    "archived_at IS NULL AND session_id IN "
    "(SELECT id FROM conversation_sessions WHERE archived_at IS NULL)"
)


# ============================================================
# PROJECT INFO
# ============================================================

def get_project_info(conn):

    row = conn.execute(
        "SELECT * FROM project_info ORDER BY id LIMIT 1"
    ).fetchone()

    return dict(row) if row else None


def update_project_info(conn, updates, now):

    fields = list(updates.keys())

    if not fields:
        return get_project_info(conn)

    set_clause = ", ".join(f"{f} = ?" for f in fields)
    values = [updates[f] for f in fields]

    conn.execute(
        f"UPDATE project_info SET {set_clause}, updated_at = ? "
        f"WHERE id = (SELECT id FROM project_info ORDER BY id LIMIT 1)",
        values + [now]
    )

    return get_project_info(conn)


# ============================================================
# SYSTEM CONFIGURATION
# ============================================================

def get_latest_configuration(conn):

    row = conn.execute(
        "SELECT * FROM system_configuration ORDER BY id DESC LIMIT 1"
    ).fetchone()

    return dict(row) if row else None


def insert_configuration(conn, config, now):

    cursor = conn.execute(
        """
        INSERT INTO system_configuration (
            embedding_model, llm_provider, llm_model, vector_database,
            top_k, similarity_threshold, document_count, index_path,
            created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            config.get("embedding_model"),
            config.get("llm_provider"),
            config.get("llm_model"),
            config.get("vector_database"),
            config.get("top_k"),
            config.get("similarity_threshold"),
            config.get("document_count"),
            config.get("index_path"),
            now,
            now
        )
    )

    return cursor.lastrowid


# ============================================================
# CONVERSATION SESSIONS
# ============================================================

def insert_session(conn, session_identifier, now):

    cursor = conn.execute(
        """
        INSERT INTO conversation_sessions (
            session_identifier, started_at, last_activity,
            message_count, status
        ) VALUES (?, ?, ?, 0, 'active')
        """,
        (session_identifier, now, now)
    )

    return cursor.lastrowid


def get_session_by_identifier(conn, session_identifier):

    row = conn.execute(
        "SELECT * FROM conversation_sessions WHERE session_identifier = ?",
        (session_identifier,)
    ).fetchone()

    return dict(row) if row else None


def touch_session(conn, session_id, now):

    conn.execute(
        """
        UPDATE conversation_sessions
        SET last_activity = ?, message_count = message_count + 1
        WHERE id = ?
        """,
        (now, session_id)
    )


def list_sessions(conn, limit=50):

    rows = conn.execute(
        """
        SELECT * FROM conversation_sessions
        WHERE archived_at IS NULL
        ORDER BY last_activity DESC
        LIMIT ?
        """,
        (limit,)
    ).fetchall()

    return [dict(r) for r in rows]


def archive_session(conn, session_id, now):
    """Hides the session from listings. The row and everything linked
    to it are kept - nothing is removed from the database."""

    conn.execute(
        "UPDATE conversation_sessions SET archived_at = ? WHERE id = ?",
        (now, session_id)
    )


# ============================================================
# QUESTIONS
# ============================================================

def insert_question(
    conn, session_id, question_text, normalized_question, now
):

    cursor = conn.execute(
        """
        INSERT INTO questions (
            session_id, question_text, normalized_question,
            question_length, status, created_at
        ) VALUES (?, ?, ?, ?, 'received', ?)
        """,
        (
            session_id,
            question_text,
            normalized_question,
            len(question_text),
            now
        )
    )

    return cursor.lastrowid


def update_question_status(conn, question_id, status):

    conn.execute(
        "UPDATE questions SET status = ? WHERE id = ?",
        (status, question_id)
    )


def get_question(conn, question_id):

    row = conn.execute(
        "SELECT * FROM questions WHERE id = ?", (question_id,)
    ).fetchone()

    return dict(row) if row else None


def list_questions_by_session(conn, session_id, limit=100):

    rows = conn.execute(
        """
        SELECT * FROM questions
        WHERE session_id = ? AND """ + VISIBLE_QUESTION + """
        ORDER BY created_at DESC
        LIMIT ?
        """,
        (session_id, limit)
    ).fetchall()

    return [dict(r) for r in rows]


def search_questions(conn, search_term, limit=50):

    rows = conn.execute(
        """
        SELECT * FROM questions
        WHERE normalized_question LIKE ? AND """ + VISIBLE_QUESTION + """
        ORDER BY created_at DESC
        LIMIT ?
        """,
        (f"%{search_term.lower()}%", limit)
    ).fetchall()

    return [dict(r) for r in rows]


def list_recent_questions(conn, limit=50):

    rows = conn.execute(
        "SELECT * FROM questions WHERE " + VISIBLE_QUESTION + " "
        "ORDER BY created_at DESC LIMIT ?",
        (limit,)
    ).fetchall()

    return [dict(r) for r in rows]


def archive_question(conn, question_id, now):
    """Hides the question from history and search. Its answer, sources,
    and performance metrics are kept, and it still counts in analytics."""

    conn.execute(
        "UPDATE questions SET archived_at = ? WHERE id = ?",
        (now, question_id)
    )


# ============================================================
# GENERATED ANSWERS
# ============================================================

def insert_answer(
    conn, question_id, answer_text, response_status,
    model_name, prompt_version, generation_time, now
):

    cursor = conn.execute(
        """
        INSERT INTO generated_answers (
            question_id, answer_text, response_status, model_name,
            prompt_version, generation_time, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            question_id, answer_text, response_status, model_name,
            prompt_version, generation_time, now
        )
    )

    return cursor.lastrowid


def get_answer_by_question(conn, question_id):

    row = conn.execute(
        """
        SELECT * FROM generated_answers
        WHERE question_id = ?
        ORDER BY id DESC LIMIT 1
        """,
        (question_id,)
    ).fetchone()

    return dict(row) if row else None


# ============================================================
# RETRIEVED SOURCES
# ============================================================

def insert_sources(conn, question_id, sources, now):
    """`sources` is a list of dicts with keys: document_id,
    retrieval_rank, similarity_score, source_name, source_url."""

    conn.executemany(
        """
        INSERT INTO retrieved_sources (
            question_id, document_id, retrieval_rank, similarity_score,
            source_name, source_url, retrieved_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                question_id,
                s.get("document_id"),
                s.get("retrieval_rank"),
                s.get("similarity_score"),
                s.get("source_name"),
                s.get("source_url"),
                now
            )
            for s in sources
        ]
    )


def get_sources_by_question(conn, question_id):

    rows = conn.execute(
        """
        SELECT * FROM retrieved_sources
        WHERE question_id = ?
        ORDER BY retrieval_rank ASC
        """,
        (question_id,)
    ).fetchall()

    return [dict(r) for r in rows]


# ============================================================
# PERFORMANCE METRICS
# ============================================================

def insert_performance_metrics(
    conn, question_id, embedding_time, retrieval_time,
    generation_time, total_response_time,
    retrieved_document_count, now
):

    cursor = conn.execute(
        """
        INSERT INTO performance_metrics (
            question_id, embedding_time, retrieval_time, generation_time,
            total_response_time, retrieved_document_count, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            question_id, embedding_time, retrieval_time, generation_time,
            total_response_time, retrieved_document_count, now
        )
    )

    return cursor.lastrowid


def get_performance_by_question(conn, question_id):

    row = conn.execute(
        "SELECT * FROM performance_metrics WHERE question_id = ?",
        (question_id,)
    ).fetchone()

    return dict(row) if row else None


def average_response_time(conn):

    row = conn.execute(
        "SELECT AVG(total_response_time) AS avg_time FROM performance_metrics"
    ).fetchone()

    return row["avg_time"] if row and row["avg_time"] is not None else None


def average_retrieval_time(conn):

    row = conn.execute(
        "SELECT AVG(retrieval_time) AS avg_time FROM performance_metrics"
    ).fetchone()

    return row["avg_time"] if row and row["avg_time"] is not None else None


# ============================================================
# MEDICAL DOCUMENTS
# ============================================================

def insert_documents_bulk(conn, rows):
    """`rows` is a list of tuples matching the column order below."""

    conn.executemany(
        """
        INSERT OR REPLACE INTO medical_documents (
            id, document_group_id, chunk_number, original_question,
            medical_information, category, question_type,
            question_focus, source_name, source_url, document_hash,
            created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows
    )


def count_documents(conn):

    row = conn.execute(
        "SELECT COUNT(*) AS n FROM medical_documents"
    ).fetchone()

    return row["n"] if row else 0


def get_document_by_id(conn, document_id):

    row = conn.execute(
        "SELECT * FROM medical_documents WHERE id = ?",
        (document_id,)
    ).fetchone()

    return dict(row) if row else None


def search_documents(conn, search_term, limit=50):

    rows = conn.execute(
        """
        SELECT * FROM medical_documents
        WHERE original_question LIKE ?
        LIMIT ?
        """,
        (f"%{search_term}%", limit)
    ).fetchall()

    return [dict(r) for r in rows]


def find_duplicate_hashes(conn, document_hash):

    rows = conn.execute(
        "SELECT id FROM medical_documents WHERE document_hash = ?",
        (document_hash,)
    ).fetchall()

    return [r["id"] for r in rows]


# ============================================================
# EVALUATION RESULTS
# ============================================================

def insert_evaluation_result(conn, data, now):

    cursor = conn.execute(
        """
        INSERT INTO evaluation_results (
            evaluation_run_id, dataset_name, embedding_model,
            retrieval_configuration, hit_at_1, hit_at_3, hit_at_5, mrr,
            groundedness_score, groundedness_sample_size,
            total_questions, execution_time, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            data["evaluation_run_id"],
            data.get("dataset_name"),
            data.get("embedding_model"),
            data.get("retrieval_configuration"),
            data.get("hit_at_1"),
            data.get("hit_at_3"),
            data.get("hit_at_5"),
            data.get("mrr"),
            data.get("groundedness_score"),
            data.get("groundedness_sample_size"),
            data.get("total_questions"),
            data.get("execution_time"),
            now
        )
    )

    return cursor.lastrowid


def list_evaluation_results(conn, limit=20):

    rows = conn.execute(
        "SELECT * FROM evaluation_results ORDER BY created_at DESC LIMIT ?",
        (limit,)
    ).fetchall()

    return [dict(r) for r in rows]


def find_evaluation_by_metrics(conn, data):

    row = conn.execute(
        """
        SELECT id FROM evaluation_results
        WHERE hit_at_1 IS ? AND hit_at_3 IS ? AND hit_at_5 IS ?
          AND mrr IS ? AND total_questions IS ?
          AND groundedness_score IS ?
        LIMIT 1
        """,
        (
            data.get("hit_at_1"), data.get("hit_at_3"),
            data.get("hit_at_5"), data.get("mrr"),
            data.get("total_questions"), data.get("groundedness_score")
        )
    ).fetchone()

    return row["id"] if row else None


def get_latest_evaluation_result(conn):

    row = conn.execute(
        "SELECT * FROM evaluation_results ORDER BY created_at DESC LIMIT 1"
    ).fetchone()

    return dict(row) if row else None


# ============================================================
# ERROR LOGS
# ============================================================

def insert_error_log(
    conn, error_type, error_message, component, request_id, now
):

    cursor = conn.execute(
        """
        INSERT INTO error_logs (
            error_type, error_message, component, request_id, created_at
        ) VALUES (?, ?, ?, ?, ?)
        """,
        (error_type, error_message, component, request_id, now)
    )

    return cursor.lastrowid


def list_error_logs(conn, limit=50):

    rows = conn.execute(
        "SELECT * FROM error_logs ORDER BY created_at DESC LIMIT ?",
        (limit,)
    ).fetchall()

    return [dict(r) for r in rows]


# ============================================================
# ANALYTICS (cross-table aggregates)
# ============================================================

def count_rows(conn, table):

    row = conn.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()

    return row["n"] if row else 0


def count_answers_by_status(conn):

    rows = conn.execute(
        """
        SELECT response_status, COUNT(*) AS n
        FROM generated_answers
        GROUP BY response_status
        """
    ).fetchall()

    return {r["response_status"]: r["n"] for r in rows}


def questions_per_day(conn, limit_days=14):

    rows = conn.execute(
        """
        SELECT DATE(created_at) AS day, COUNT(*) AS n
        FROM questions
        GROUP BY day
        ORDER BY day DESC
        LIMIT ?
        """,
        (limit_days,)
    ).fetchall()

    return [dict(r) for r in rows]


def most_frequent_questions(conn, limit=10):
    """Groups by the normalized question text only - no user or
    session identity is included, since this is meant for spotting
    common topics, not tracking individuals."""

    rows = conn.execute(
        """
        SELECT normalized_question, COUNT(*) AS n
        FROM questions
        WHERE normalized_question IS NOT NULL AND normalized_question != ''
        GROUP BY normalized_question
        ORDER BY n DESC, normalized_question ASC
        LIMIT ?
        """,
        (limit,)
    ).fetchall()

    return [dict(r) for r in rows]

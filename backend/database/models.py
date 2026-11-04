# ============================================================
# SCHEMA DEFINITION
# ============================================================
# Plain SQL DDL rather than an ORM model layer - see the note in
# backend/database/connection.py for why this project skips
# SQLAlchemy. Each statement is idempotent (IF NOT EXISTS) so
# init_db() is safe to call on every app start.
# ============================================================

SCHEMA_STATEMENTS = [

    # --------------------------------------------------------
    # PROJECT INFO (singleton row)
    # --------------------------------------------------------
    """
    CREATE TABLE IF NOT EXISTS project_info (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        project_name TEXT NOT NULL,
        project_description TEXT,
        project_version TEXT,
        project_status TEXT NOT NULL DEFAULT 'active',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,

    # --------------------------------------------------------
    # SYSTEM CONFIGURATION (singleton row, refreshed at runtime)
    # --------------------------------------------------------
    """
    CREATE TABLE IF NOT EXISTS system_configuration (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        embedding_model TEXT,
        llm_provider TEXT,
        llm_model TEXT,
        vector_database TEXT,
        top_k INTEGER,
        similarity_threshold REAL,
        document_count INTEGER,
        index_path TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,

    # --------------------------------------------------------
    # MEDICAL DOCUMENTS (metadata only - not the FAISS index)
    # id intentionally equals the source chunk_id / FAISS index
    # position, since that is already the stable identifier
    # rag.py uses to look documents up.
    # --------------------------------------------------------
    """
    CREATE TABLE IF NOT EXISTS medical_documents (
        id INTEGER PRIMARY KEY,
        document_group_id INTEGER,
        chunk_number INTEGER,
        original_question TEXT,
        medical_information TEXT,
        category TEXT,
        question_type TEXT,
        question_focus TEXT,
        source_name TEXT,
        source_url TEXT,
        document_hash TEXT,
        created_at TEXT NOT NULL
    )
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_documents_hash
        ON medical_documents(document_hash)
    """,

    # --------------------------------------------------------
    # CONVERSATION SESSIONS
    # --------------------------------------------------------
    """
    CREATE TABLE IF NOT EXISTS conversation_sessions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_identifier TEXT NOT NULL UNIQUE,
        started_at TEXT NOT NULL,
        last_activity TEXT NOT NULL,
        message_count INTEGER NOT NULL DEFAULT 0,
        status TEXT NOT NULL DEFAULT 'active',
        archived_at TEXT
    )
    """,

    # --------------------------------------------------------
    # QUESTIONS
    # --------------------------------------------------------
    """
    CREATE TABLE IF NOT EXISTS questions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id INTEGER NOT NULL,
        question_text TEXT NOT NULL,
        normalized_question TEXT,
        question_length INTEGER,
        status TEXT NOT NULL DEFAULT 'received',
        created_at TEXT NOT NULL,
        archived_at TEXT,
        FOREIGN KEY (session_id)
            REFERENCES conversation_sessions(id)
            ON DELETE CASCADE
    )
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_questions_session
        ON questions(session_id)
    """,

    # --------------------------------------------------------
    # GENERATED ANSWERS
    # --------------------------------------------------------
    """
    CREATE TABLE IF NOT EXISTS generated_answers (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        question_id INTEGER NOT NULL,
        answer_text TEXT,
        response_status TEXT NOT NULL,
        model_name TEXT,
        prompt_version TEXT,
        generation_time REAL,
        created_at TEXT NOT NULL,
        FOREIGN KEY (question_id)
            REFERENCES questions(id)
            ON DELETE CASCADE
    )
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_answers_question
        ON generated_answers(question_id)
    """,

    # --------------------------------------------------------
    # RETRIEVED SOURCES
    # document_id intentionally has NO foreign-key constraint: it is
    # a soft reference to medical_documents.id (populated whenever a
    # document import has been run) used for joins/display, but
    # recording what was retrieved for a live question must never
    # fail just because the separate metadata-import maintenance
    # task hasn't been (re)run.
    # --------------------------------------------------------
    """
    CREATE TABLE IF NOT EXISTS retrieved_sources (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        question_id INTEGER NOT NULL,
        document_id INTEGER,
        retrieval_rank INTEGER NOT NULL,
        similarity_score REAL NOT NULL,
        source_name TEXT,
        source_url TEXT,
        retrieved_at TEXT NOT NULL,
        FOREIGN KEY (question_id)
            REFERENCES questions(id)
            ON DELETE CASCADE
    )
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_sources_question
        ON retrieved_sources(question_id)
    """,

    # --------------------------------------------------------
    # PERFORMANCE METRICS
    # --------------------------------------------------------
    """
    CREATE TABLE IF NOT EXISTS performance_metrics (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        question_id INTEGER NOT NULL,
        embedding_time REAL,
        retrieval_time REAL,
        generation_time REAL,
        total_response_time REAL,
        retrieved_document_count INTEGER,
        created_at TEXT NOT NULL,
        FOREIGN KEY (question_id)
            REFERENCES questions(id)
            ON DELETE CASCADE
    )
    """,

    # --------------------------------------------------------
    # EVALUATION RESULTS (independent of live conversations)
    # --------------------------------------------------------
    """
    CREATE TABLE IF NOT EXISTS evaluation_results (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        evaluation_run_id TEXT NOT NULL UNIQUE,
        dataset_name TEXT,
        embedding_model TEXT,
        retrieval_configuration TEXT,
        hit_at_1 REAL,
        hit_at_3 REAL,
        hit_at_5 REAL,
        mrr REAL,
        groundedness_score REAL,
        groundedness_sample_size INTEGER,
        total_questions INTEGER,
        execution_time REAL,
        created_at TEXT NOT NULL
    )
    """,

    # --------------------------------------------------------
    # ERROR LOGS (independent, loose reference only)
    # --------------------------------------------------------
    """
    CREATE TABLE IF NOT EXISTS error_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        error_type TEXT NOT NULL,
        error_message TEXT,
        component TEXT,
        request_id TEXT,
        created_at TEXT NOT NULL
    )
    """
]

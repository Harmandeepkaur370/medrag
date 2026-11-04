from backend.services import (
    session_service, answer_service, rag_service, analytics_service
)


def _fake_retrieve(question, top_k=5):

    return [
        {"score": 0.9, "index": 1, "document": {
            "document_source": "GHR", "document_url": "http://x",
            "question": "q", "text": "Answer: info"
        }}
    ]


def _fake_build_context(results):
    return "context"


def _fake_generate(question, context):
    return "answer text", "openai/gpt-oss-120b"


def test_dashboard_overview_reflects_real_data(db_path):

    session = session_service.create_session(db_path=db_path)

    rag_service.ask_question(
        "What is asthma?", session["id"],
        retrieve_fn=_fake_retrieve, build_context_fn=_fake_build_context,
        generate_fn=_fake_generate, db_path=db_path
    )

    rag_service.ask_question(
        "What is diabetes?", session["id"],
        retrieve_fn=_fake_retrieve, build_context_fn=_fake_build_context,
        generate_fn=_fake_generate, db_path=db_path
    )

    overview = analytics_service.get_dashboard_overview(db_path=db_path)

    assert overview["total_questions"] == 2
    assert overview["total_sessions"] == 1
    assert overview["successful_answers"] == 2
    assert overview["failed_answers"] == 0
    assert overview["average_response_time"] is not None
    assert overview["average_response_time"] > 0


def test_archived_questions_still_count_in_analytics(db_path):

    session = session_service.create_session(db_path=db_path)

    rag_service.ask_question(
        "What is asthma?", session["id"],
        retrieve_fn=_fake_retrieve, build_context_fn=_fake_build_context,
        generate_fn=_fake_generate, db_path=db_path
    )

    from backend.services import question_service
    question_service.archive_question(1, db_path=db_path)

    overview = analytics_service.get_dashboard_overview(db_path=db_path)

    assert overview["total_questions"] == 1
    assert overview["successful_answers"] == 1


def test_dashboard_overview_empty_database(db_path):

    overview = analytics_service.get_dashboard_overview(db_path=db_path)

    assert overview["total_questions"] == 0
    assert overview["average_response_time"] is None


def test_most_frequent_questions_groups_by_text(db_path):

    session = session_service.create_session(db_path=db_path)

    rag_service.ask_question(
        "What is asthma?", session["id"],
        retrieve_fn=_fake_retrieve, build_context_fn=_fake_build_context,
        generate_fn=_fake_generate, db_path=db_path
    )
    rag_service.ask_question(
        "what is asthma?", session["id"],
        retrieve_fn=_fake_retrieve, build_context_fn=_fake_build_context,
        generate_fn=_fake_generate, db_path=db_path
    )
    rag_service.ask_question(
        "What is diabetes?", session["id"],
        retrieve_fn=_fake_retrieve, build_context_fn=_fake_build_context,
        generate_fn=_fake_generate, db_path=db_path
    )

    top = analytics_service.get_most_frequent_questions(db_path=db_path)

    assert top[0]["normalized_question"] == "what is asthma?"
    assert top[0]["n"] == 2

    # No session or user identity leaks into the aggregate.
    assert "session_id" not in top[0]


def test_error_log_written_without_crashing_request(db_path):

    session = session_service.create_session(db_path=db_path)

    def failing_generate(question, context):
        raise RuntimeError("boom")

    response = rag_service.ask_question(
        "What is asthma?", session["id"],
        retrieve_fn=_fake_retrieve, build_context_fn=_fake_build_context,
        generate_fn=failing_generate, db_path=db_path
    )

    assert response.status == "error"

    errors = analytics_service.get_error_summary(db_path=db_path)

    assert len(errors) == 1
    assert errors[0]["error_type"] == "RuntimeError"
    assert "boom" in errors[0]["error_message"]

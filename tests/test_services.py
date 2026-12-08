import pytest

from backend.exceptions import ValidationError, NotFoundError
from backend.services import (
    session_service,
    question_service,
    answer_service,
    retrieval_service,
    evaluation_service,
    rag_service,
    project_service
)


# ============================================================
# SESSIONS
# ============================================================

def test_create_and_fetch_session(db_path):

    session = session_service.create_session(db_path=db_path)

    assert session["id"] is not None
    assert session["status"] == "active"

    sessions = session_service.list_sessions(db_path=db_path)

    assert len(sessions) == 1


def test_get_or_create_session_is_idempotent(db_path):

    first = session_service.get_or_create_session(
        "fixed-id-123", db_path=db_path
    )
    second = session_service.get_or_create_session(
        "fixed-id-123", db_path=db_path
    )

    assert first["id"] == second["id"]


def test_archive_session_hides_it_but_keeps_data(db_path):

    session = session_service.create_session(db_path=db_path)

    question_service.save_question(
        session["id"], "What is diabetes?", db_path=db_path
    )

    session_service.archive_session(session["id"], db_path=db_path)

    assert session_service.list_sessions(db_path=db_path) == []
    assert question_service.get_history(session["id"], db_path=db_path) == []

    # The question row still exists and can still be fetched by id.
    assert question_service.get_question(
        1, db_path=db_path
    )["question_text"] == "What is diabetes?"


def test_archive_question_hides_from_history_and_search(db_path):

    session = session_service.create_session(db_path=db_path)

    kept = question_service.save_question(
        session["id"], "What is asthma?", db_path=db_path
    )
    archived = question_service.save_question(
        session["id"], "What is measles?", db_path=db_path
    )

    question_service.archive_question(archived["id"], db_path=db_path)

    history = question_service.get_history(session["id"], db_path=db_path)

    assert [q["id"] for q in history] == [kept["id"]]
    assert question_service.search_questions("measles", db_path=db_path) == []

    # Still stored and retrievable by id.
    assert question_service.get_question(
        archived["id"], db_path=db_path
    )["question_text"] == "What is measles?"


# ============================================================
# QUESTIONS
# ============================================================

def test_save_question_rejects_empty_text(db_path):

    session = session_service.create_session(db_path=db_path)

    with pytest.raises(ValidationError):
        question_service.save_question(session["id"], "   ", db_path=db_path)


def test_save_and_fetch_question(db_path):

    session = session_service.create_session(db_path=db_path)

    saved = question_service.save_question(
        session["id"], "  What causes migraines?  ", db_path=db_path
    )

    assert saved["question_text"] == "What causes migraines?"
    assert saved["normalized_question"] == "what causes migraines?"

    fetched = question_service.get_question(saved["id"], db_path=db_path)

    assert fetched["id"] == saved["id"]


def test_get_question_raises_not_found(db_path):

    with pytest.raises(NotFoundError):
        question_service.get_question(999999, db_path=db_path)


def test_search_questions(db_path):

    session = session_service.create_session(db_path=db_path)

    question_service.save_question(
        session["id"], "What are the symptoms of asthma?", db_path=db_path
    )
    question_service.save_question(
        session["id"], "How is diabetes treated?", db_path=db_path
    )

    results = question_service.search_questions("asthma", db_path=db_path)

    assert len(results) == 1
    assert "asthma" in results[0]["normalized_question"]


# ============================================================
# ANSWERS + SOURCES
# ============================================================

def test_save_answer_and_link_to_question(db_path):

    session = session_service.create_session(db_path=db_path)

    question = question_service.save_question(
        session["id"], "What is hypertension?", db_path=db_path
    )

    answer_service.save_answer(
        question["id"], "Hypertension is high blood pressure.",
        "success", "openai/gpt-oss-120b", 1.23, db_path=db_path
    )

    record = answer_service.get_question_answer_record(
        question["id"], db_path=db_path
    )

    assert record["answer"]["answer_text"] == (
        "Hypertension is high blood pressure."
    )
    assert record["answer"]["model_name"] == "openai/gpt-oss-120b"


def test_save_sources_preserves_rank_and_score(db_path):

    session = session_service.create_session(db_path=db_path)

    question = question_service.save_question(
        session["id"], "What is asthma?", db_path=db_path
    )

    fake_results = [
        {"score": 0.91, "index": 3, "document": {
            "document_source": "GHR", "document_url": "http://x"
        }},
        {"score": 0.77, "index": 9, "document": {
            "document_source": "GARD", "document_url": "http://y"
        }}
    ]

    sources = retrieval_service.save_sources(
        question["id"], fake_results, db_path=db_path
    )

    assert len(sources) == 2
    assert sources[0]["retrieval_rank"] == 1
    assert sources[0]["similarity_score"] == 0.91
    assert sources[1]["retrieval_rank"] == 2


# ============================================================
# EVALUATION RESULTS
# ============================================================

def test_save_and_list_evaluation_runs(db_path):

    evaluation_service.save_evaluation_run(
        hit_at_1=0.315, hit_at_3=0.495, hit_at_5=0.54, mrr=0.4154,
        total_questions=200, embedding_model="all-MiniLM-L6-v2",
        groundedness_score=4.6, groundedness_sample_size=10,
        db_path=db_path
    )

    evaluation_service.save_evaluation_run(
        hit_at_1=0.33, hit_at_3=0.50, hit_at_5=0.55, mrr=0.42,
        total_questions=200, embedding_model="all-MiniLM-L6-v2",
        db_path=db_path
    )

    runs = evaluation_service.list_runs(db_path=db_path)

    assert len(runs) == 2

    latest = evaluation_service.get_latest_run(db_path=db_path)

    assert latest["hit_at_1"] == 0.33


def test_compare_runs_computes_deltas():

    run_a = {"hit_at_1": 0.30, "hit_at_3": 0.5, "hit_at_5": 0.5,
              "mrr": 0.4, "groundedness_score": None}
    run_b = {"hit_at_1": 0.35, "hit_at_3": 0.5, "hit_at_5": 0.5,
              "mrr": 0.42, "groundedness_score": 4.6}

    deltas = evaluation_service.compare_runs(run_a, run_b)

    assert round(deltas["hit_at_1"], 5) == 0.05
    assert deltas["groundedness_score"] is None


# ============================================================
# PROJECT INFO
# ============================================================

def test_update_project_info_ignores_unknown_fields(db_path):

    updated = project_service.update_project_info(
        {"project_status": "maintenance", "not_a_real_field": "x"},
        db_path=db_path
    )

    assert updated["project_status"] == "maintenance"
    assert "not_a_real_field" not in updated


# ============================================================
# RAG SERVICE (mocked retrieval + generation - no real LLM calls)
# ============================================================

def _fake_retrieve(question, top_k=5):

    return [
        {"score": 0.9, "index": 1, "document": {
            "document_source": "GHR", "document_url": "http://x",
            "question": "q", "text": "Answer: info"
        }}
    ]


def _fake_build_context(results):

    return "context"


def _fake_generate_success(question, context):

    return "A grounded answer.", "openai/gpt-oss-120b"


def _fake_generate_failure(question, context):

    raise RuntimeError("simulated LLM failure")


def _fake_retrieve_empty(question, top_k=5):

    return []


def _fake_generate_refusal(question, context):

    return (
        "The retrieved context does not contain enough information "
        "to answer this question.",
        "openai/gpt-oss-120b"
    )


def test_rag_service_success_path(db_path):

    session = session_service.create_session(db_path=db_path)

    response = rag_service.ask_question(
        "What are the symptoms of flu?", session["id"],
        retrieve_fn=_fake_retrieve,
        build_context_fn=_fake_build_context,
        generate_fn=_fake_generate_success,
        db_path=db_path
    )

    assert response.status == "success"
    assert response.answer == "A grounded answer."
    assert len(response.sources) == 1
    assert response.performance.retrieved_document_count == 1

    stored = answer_service.get_question_answer_record(
        response.question_id, db_path=db_path
    )

    assert stored["question"]["status"] == "answered"
    assert stored["answer"]["response_status"] == "success"
    assert len(stored["sources"]) == 1


def test_rag_service_handles_generation_failure(db_path):

    session = session_service.create_session(db_path=db_path)

    response = rag_service.ask_question(
        "What are the symptoms of flu?", session["id"],
        retrieve_fn=_fake_retrieve,
        build_context_fn=_fake_build_context,
        generate_fn=_fake_generate_failure,
        db_path=db_path
    )

    assert response.status == "error"
    assert response.error_message is not None

    stored = answer_service.get_question_answer_record(
        response.question_id, db_path=db_path
    )

    assert stored["question"]["status"] == "failed"
    assert stored["answer"]["response_status"] == "error"

    # Sources retrieved before the failure are still preserved for
    # debugging, per the spec's "store failed responses appropriately".
    assert len(stored["sources"]) == 1


def test_rag_service_handles_no_evidence(db_path):

    session = session_service.create_session(db_path=db_path)

    response = rag_service.ask_question(
        "asdkjaslkdj nonsense query", session["id"],
        retrieve_fn=_fake_retrieve_empty,
        build_context_fn=_fake_build_context,
        generate_fn=_fake_generate_success,
        db_path=db_path
    )

    assert response.status == "no_evidence"
    assert response.sources == []


def test_rag_service_refusal_answer_returns_no_evidence(db_path):

    session = session_service.create_session(db_path=db_path)

    response = rag_service.ask_question(
        "What is the newest cancer treatment approved in 2026?",
        session["id"],
        retrieve_fn=_fake_retrieve,
        build_context_fn=_fake_build_context,
        generate_fn=_fake_generate_refusal,
        db_path=db_path
    )

    # The model refused, so the retrieved chunks are not evidence:
    # no scores or links are returned, even though retrieval found
    # a document.
    assert response.status == "no_evidence"
    assert response.sources == []

    stored = answer_service.get_question_answer_record(
        response.question_id, db_path=db_path
    )

    assert stored["answer"]["response_status"] == "no_evidence"
    assert len(stored["sources"]) == 0


def _fake_generate_sorry_refusal(question, context):

    # The exact refusal wording seen live on 8 December 2026:
    # "I'm sorry, but the provided medical context does not
    # contain any information about 'latest songs.'"
    return (
        "I'm sorry, but the provided medical context does not "
        "contain any information about 'latest songs.'",
        "openai/gpt-oss-120b"
    )


def _fake_generate_exact_refusal(question, context):

    # The exact sentence the system prompt now instructs.
    return (
        "I could not find relevant information in the medical "
        "knowledge base to answer this question.",
        "openai/gpt-oss-120b"
    )


def _fake_generate_answer_mentioning_unknown(question, context):

    # A real answer that mentions unknown things only AFTER the
    # opening: the evidence must still be shown.
    filler = "The standard treatment is rest and fluids. " * 12
    return (
        filler + "Researchers don't know the exact cause yet.",
        "openai/gpt-oss-120b"
    )


def test_rag_service_sorry_refusal_returns_no_evidence(db_path):

    session = session_service.create_session(db_path=db_path)

    response = rag_service.ask_question(
        "latest songs",
        session["id"],
        retrieve_fn=_fake_retrieve,
        build_context_fn=_fake_build_context,
        generate_fn=_fake_generate_sorry_refusal,
        db_path=db_path
    )

    # The model refused in its own words, so the retrieved chunks
    # are not evidence: no scores or links are returned, even
    # though retrieval found a document.
    assert response.status == "no_evidence"
    assert response.sources == []

    stored = answer_service.get_question_answer_record(
        response.question_id, db_path=db_path
    )

    assert stored["answer"]["response_status"] == "no_evidence"
    assert len(stored["sources"]) == 0


def test_rag_service_exact_refusal_sentence_returns_no_evidence(db_path):

    session = session_service.create_session(db_path=db_path)

    response = rag_service.ask_question(
        "What is the newest cancer treatment approved in 2026?",
        session["id"],
        retrieve_fn=_fake_retrieve,
        build_context_fn=_fake_build_context,
        generate_fn=_fake_generate_exact_refusal,
        db_path=db_path
    )

    assert response.status == "no_evidence"
    assert response.sources == []


def test_rag_service_answer_mentioning_unknown_late_keeps_sources(db_path):

    session = session_service.create_session(db_path=db_path)

    response = rag_service.ask_question(
        "What are the symptoms of flu?", session["id"],
        retrieve_fn=_fake_retrieve,
        build_context_fn=_fake_build_context,
        generate_fn=_fake_generate_answer_mentioning_unknown,
        db_path=db_path
    )

    # "don't know" appears only after 300 characters, inside a
    # genuine answer, so it is not a refusal: sources stay.
    assert response.status == "success"
    assert len(response.sources) == 1


def test_rag_service_rejects_empty_question(db_path):

    session = session_service.create_session(db_path=db_path)

    with pytest.raises(ValidationError):

        rag_service.ask_question(
            "   ", session["id"],
            retrieve_fn=_fake_retrieve,
            build_context_fn=_fake_build_context,
            generate_fn=_fake_generate_success,
            db_path=db_path
        )


def test_import_evaluation_json_is_idempotent(tmp_path, db_path):

    import json

    results_file = tmp_path / "evaluation_results.json"

    results_file.write_text(json.dumps({
        "evaluation_questions": 200,
        "faiss_vectors": 34663,
        "top_k": 5,
        "embedding_model": "all-MiniLM-L6-v2",
        "hit_at_1": 0.315,
        "hit_at_3": 0.495,
        "hit_at_5": 0.54,
        "mrr": 0.4154,
        "topk_sweep": {"1": 0.315, "3": 0.495, "5": 0.54},
        "groundedness_score": 4.6,
        "groundedness_sample_size": 10,
        "evaluation_timestamp": "2026-09-19 20:32:06"
    }))

    first = evaluation_service.import_evaluation_json(
        str(results_file), db_path=db_path
    )
    second = evaluation_service.import_evaluation_json(
        str(results_file), db_path=db_path
    )

    assert first is not None
    assert second is None
    assert len(evaluation_service.list_runs(db_path=db_path)) == 1


def test_import_evaluation_json_missing_file_is_noop(tmp_path, db_path):

    result = evaluation_service.import_evaluation_json(
        str(tmp_path / "does_not_exist.json"), db_path=db_path
    )

    assert result is None
    assert evaluation_service.list_runs(db_path=db_path) == []

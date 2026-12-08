import time
import traceback
from datetime import datetime, timezone

from backend.database.connection import get_connection
from backend.database import repositories as repo
from backend.exceptions import ValidationError
from backend.logger import get_logger
from backend.schemas import RAGResponse, SourceItem, PerformanceInfo

logger = get_logger(__name__)


def _now():
    return datetime.now(timezone.utc).isoformat()


def _normalize(text):
    return " ".join(text.strip().lower().split())


def _log_error(error_type, message, component, request_id, db_path):

    try:

        with get_connection(db_path) as conn:

            repo.insert_error_log(
                conn, error_type, message[:2000], component,
                str(request_id) if request_id is not None else None,
                _now()
            )

    except Exception:

        # Error logging must never itself take down the request.
        logger.exception("Failed to write to error_logs")


# Phrases the model uses when the retrieved context does not hold the
# answer. The system prompt in rag.py tells it to reply with one exact
# sentence when the evidence is not enough, so a generated answer
# containing one of these phrases is a refusal, not an answer. In that
# case the retrieved chunks are not evidence for anything, and they
# must not be shown or stored as evidence.
_REFUSAL_PHRASES = (
    "not enough information",
    "does not contain enough",
    "do not contain enough",
    "doesn't contain enough",
    "does not contain information",
    "does not contain any information",
    "could not find",
    "couldn't find",
    "i could not find relevant information",
    "no relevant information",
    "insufficient information",
    "not contain sufficient",
    "no information in the retrieved",
    "cannot answer",
    "can't answer",
    "unable to answer",
    "not able to answer",
)


# Short refusal openings. These words also appear inside genuine
# answers ("researchers don't know the exact cause yet"), so they
# are only checked at the start of the answer, where a refusal
# begins, never in the middle of a real answer.
_REFUSAL_OPENINGS = (
    "i'm sorry",
    "i am sorry",
    "sorry,",
    "i don't know",
    "i do not know",
    "don't know",
    "do not know",
)


def _is_insufficient_evidence(answer_text):
    text = (answer_text or "").lower()
    if any(phrase in text for phrase in _REFUSAL_PHRASES):
        return True
    opening = text[:300]
    return any(phrase in opening for phrase in _REFUSAL_OPENINGS)


def ask_question(
    question_text,
    session_id,
    retrieve_fn=None,
    build_context_fn=None,
    generate_fn=None,
    top_k=None,
    db_path=None
):
    """
    The full pipeline described in the project's workflow:

      validate -> record question -> retrieve -> store evidence ->
      generate -> store answer -> store performance -> return

    `retrieve_fn`, `build_context_fn`, `generate_fn` default to the
    real rag.py functions but can be swapped out (e.g. in tests) so
    this can run without loading FAISS/SentenceTransformer/Groq.
    """

    if question_text is None or not question_text.strip():
        raise ValidationError("Question text must not be empty.")

    cleaned_question = question_text.strip()

    if retrieve_fn is None or build_context_fn is None or generate_fn is None:

        import rag as rag_module

        retrieve_fn = retrieve_fn or rag_module.retrieve_documents
        build_context_fn = build_context_fn or rag_module.build_context
        generate_fn = generate_fn or rag_module.generate_answer
        top_k = top_k or rag_module.TOP_K

    # --------------------------------------------------------
    # RECORD THE QUESTION
    # --------------------------------------------------------

    with get_connection(db_path) as conn:

        question_id = repo.insert_question(
            conn, session_id, cleaned_question,
            _normalize(cleaned_question), _now()
        )

        repo.touch_session(conn, session_id, _now())

    total_start = time.perf_counter()

    # --------------------------------------------------------
    # RETRIEVE EVIDENCE
    # --------------------------------------------------------

    try:

        retrieval_start = time.perf_counter()

        results = retrieve_fn(cleaned_question, top_k=top_k) if top_k \
            else retrieve_fn(cleaned_question)

        retrieval_time = time.perf_counter() - retrieval_start

    except Exception as e:

        _log_error(
            type(e).__name__, str(e), "rag_service.retrieve",
            question_id, db_path
        )

        with get_connection(db_path) as conn:
            repo.update_question_status(conn, question_id, "failed")

        return RAGResponse(
            question_id=question_id,
            session_id=session_id,
            question=cleaned_question,
            answer="",
            status="error",
            created_at=_now(),
            error_message=(
                "The knowledge base could not be searched right now. "
                "Please try again."
            )
        )

    source_items = [
        SourceItem(
            document_id=r.get("index"),
            retrieval_rank=rank,
            similarity_score=float(r.get("score", 0.0)),
            source_name=r.get("document", {}).get("document_source", ""),
            source_url=r.get("document", {}).get("document_url", ""),
            original_question=r.get("document", {}).get("question", ""),
            medical_information=(
                r.get("document", {}).get("answer")
                or r.get("document", {}).get("text", "")
            )
        )
        for rank, r in enumerate(results, start=1)
    ]

    # Sources are stored only after generation, and only when the
    # answer actually rests on them (see below). A refusal is stored
    # with no sources at all.

    if not results:

        with get_connection(db_path) as conn:

            repo.update_question_status(conn, question_id, "answered")

            repo.insert_answer(
                conn, question_id, None, "no_evidence",
                None, "v1", None, _now()
            )

        return RAGResponse(
            question_id=question_id,
            session_id=session_id,
            question=cleaned_question,
            answer=(
                "I could not find relevant information in the "
                "medical knowledge base."
            ),
            sources=[],
            performance=PerformanceInfo(
                retrieval_time=retrieval_time,
                generation_time=0.0,
                total_time=time.perf_counter() - total_start,
                retrieved_document_count=0
            ),
            status="no_evidence",
            created_at=_now()
        )

    # --------------------------------------------------------
    # GENERATE THE ANSWER
    # --------------------------------------------------------

    try:

        context = build_context_fn(results)

        generation_start = time.perf_counter()

        answer_text, model_used = generate_fn(cleaned_question, context)

        generation_time = time.perf_counter() - generation_start

    except Exception as e:

        _log_error(
            type(e).__name__,
            f"{e}\n{traceback.format_exc()[-1500:]}",
            "rag_service.generate", question_id, db_path
        )

        with get_connection(db_path) as conn:

            # Sources retrieved before the failure are still preserved
            # for debugging.
            if source_items:

                repo.insert_sources(
                    conn, question_id,
                    [
                        {
                            "document_id": s.document_id,
                            "retrieval_rank": s.retrieval_rank,
                            "similarity_score": s.similarity_score,
                            "source_name": s.source_name,
                            "source_url": s.source_url
                        }
                        for s in source_items
                    ],
                    _now()
                )

            repo.update_question_status(conn, question_id, "failed")

            repo.insert_answer(
                conn, question_id, None, "error",
                None, "v1", None, _now()
            )

        return RAGResponse(
            question_id=question_id,
            session_id=session_id,
            question=cleaned_question,
            answer="",
            sources=source_items,
            status="error",
            created_at=_now(),
            error_message=(
                "The answer could not be generated right now. "
                "Please try again."
            )
        )

    total_time = time.perf_counter() - total_start

    if _is_insufficient_evidence(answer_text):

        # The model itself says the retrieved context does not hold
        # the answer, so the retrieved chunks are not evidence for
        # anything: store the refusal, record no sources, and return
        # "no_evidence" so the UI shows no scores or links.
        with get_connection(db_path) as conn:

            repo.update_question_status(conn, question_id, "answered")

            repo.insert_answer(
                conn, question_id, answer_text, "no_evidence",
                model_used, "v1", generation_time, _now()
            )

            repo.insert_performance_metrics(
                conn, question_id, None, retrieval_time, generation_time,
                total_time, 0, _now()
            )

        return RAGResponse(
            question_id=question_id,
            session_id=session_id,
            question=cleaned_question,
            answer=answer_text,
            sources=[],
            performance=PerformanceInfo(
                retrieval_time=retrieval_time,
                generation_time=generation_time,
                total_time=total_time,
                retrieved_document_count=0
            ),
            status="no_evidence",
            created_at=_now()
        )

    # --------------------------------------------------------
    # STORE ANSWER + PERFORMANCE, RETURN
    # --------------------------------------------------------

    with get_connection(db_path) as conn:

        repo.update_question_status(conn, question_id, "answered")

        if source_items:

            repo.insert_sources(
                conn, question_id,
                [
                    {
                        "document_id": s.document_id,
                        "retrieval_rank": s.retrieval_rank,
                        "similarity_score": s.similarity_score,
                        "source_name": s.source_name,
                        "source_url": s.source_url
                    }
                    for s in source_items
                ],
                _now()
            )

        repo.insert_answer(
            conn, question_id, answer_text, "success",
            model_used, "v1", generation_time, _now()
        )

        repo.insert_performance_metrics(
            conn, question_id, None, retrieval_time, generation_time,
            total_time, len(results), _now()
        )

    return RAGResponse(
        question_id=question_id,
        session_id=session_id,
        question=cleaned_question,
        answer=answer_text,
        sources=source_items,
        performance=PerformanceInfo(
            retrieval_time=retrieval_time,
            generation_time=generation_time,
            total_time=total_time,
            retrieved_document_count=len(results)
        ),
        status="success",
        created_at=_now()
    )

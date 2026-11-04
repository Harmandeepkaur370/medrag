import pytest

from backend.exceptions import ValidationError
from backend.services import question_service, session_service


def test_none_question_rejected(db_path):

    session = session_service.create_session(db_path=db_path)

    with pytest.raises(ValidationError):
        question_service.save_question(session["id"], None, db_path=db_path)


def test_whitespace_only_question_rejected(db_path):

    session = session_service.create_session(db_path=db_path)

    with pytest.raises(ValidationError):
        question_service.save_question(
            session["id"], "   \n\t  ", db_path=db_path
        )


def test_question_is_trimmed_before_storage(db_path):

    session = session_service.create_session(db_path=db_path)

    saved = question_service.save_question(
        session["id"], "  What is asthma?  ", db_path=db_path
    )

    assert saved["question_text"] == "What is asthma?"


def test_empty_search_term_returns_empty_list(db_path):

    assert question_service.search_questions("", db_path=db_path) == []
    assert question_service.search_questions("   ", db_path=db_path) == []


def test_malformed_documents_json_raises(tmp_path, db_path):

    from backend.services import document_service

    bad_file = tmp_path / "bad.json"
    bad_file.write_text("{not valid json")

    with pytest.raises(Exception):
        document_service.import_documents(
            documents_json_path=str(bad_file), db_path=db_path
        )

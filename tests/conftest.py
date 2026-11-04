import pytest

from backend.database.migrations import init_db


@pytest.fixture
def db_path(tmp_path):
    """A fresh, isolated SQLite file per test - never touches the
    real data/medrag.db."""

    path = str(tmp_path / "test_medrag.db")

    init_db(path)

    return path

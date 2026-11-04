import json
import os
import uuid
from datetime import datetime, timezone

from backend.database.connection import get_connection
from backend.database import repositories as repo


def _now():
    return datetime.now(timezone.utc).isoformat()


def save_evaluation_run(
    hit_at_1,
    hit_at_3,
    hit_at_5,
    mrr,
    total_questions,
    embedding_model,
    dataset_name="MedQuAD chunks",
    retrieval_configuration=None,
    groundedness_score=None,
    groundedness_sample_size=None,
    execution_time=None,
    db_path=None
):
    """
    Records one evaluation run as a new row - never overwrites a
    previous run, so historical results stay comparable over time.
    `retrieval_configuration` should be a dict (e.g. the topk_sweep
    values actually used); it is stored as a JSON string.
    """

    data = {
        "evaluation_run_id": str(uuid.uuid4()),
        "dataset_name": dataset_name,
        "embedding_model": embedding_model,
        "retrieval_configuration": (
            json.dumps(retrieval_configuration)
            if retrieval_configuration is not None else None
        ),
        "hit_at_1": hit_at_1,
        "hit_at_3": hit_at_3,
        "hit_at_5": hit_at_5,
        "mrr": mrr,
        "groundedness_score": groundedness_score,
        "groundedness_sample_size": groundedness_sample_size,
        "total_questions": total_questions,
        "execution_time": execution_time
    }

    with get_connection(db_path) as conn:
        repo.insert_evaluation_result(conn, data, _now())
        return repo.get_latest_evaluation_result(conn)


def import_evaluation_json(json_path, db_path=None):
    """
    Records the run currently stored in data/evaluation_results.json
    in the evaluation_results table, if it is not already there. The
    JSON file is overwritten by every evaluation.py run, so this is
    what preserves each run once it has been written. A run is matched
    on its metric values, so importing the same file twice - or after
    evaluation.py has already recorded it - adds nothing.

    The JSON does not contain a run id, a seed, or an execution time,
    so those fields are left NULL rather than reconstructed.
    """

    if not os.path.exists(json_path):
        return None

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    created_at = datetime.strptime(
        data["evaluation_timestamp"], "%Y-%m-%d %H:%M:%S"
    ).isoformat()

    record = {
        "evaluation_run_id": str(uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"{json_path}|{data['evaluation_timestamp']}|{data['mrr']}"
        )),
        "dataset_name": "MedQuAD chunks",
        "embedding_model": data.get("embedding_model"),
        "retrieval_configuration": json.dumps({
            "topk_sweep": data.get("topk_sweep"),
            "imported_from": json_path
        }),
        "hit_at_1": data.get("hit_at_1"),
        "hit_at_3": data.get("hit_at_3"),
        "hit_at_5": data.get("hit_at_5"),
        "mrr": data.get("mrr"),
        "groundedness_score": data.get("groundedness_score"),
        "groundedness_sample_size": data.get("groundedness_sample_size"),
        "total_questions": data.get("evaluation_questions"),
        "execution_time": None
    }

    with get_connection(db_path) as conn:

        if repo.find_evaluation_by_metrics(conn, record) is not None:
            return None

        repo.insert_evaluation_result(conn, record, created_at)

        return repo.get_latest_evaluation_result(conn)


def list_runs(limit=20, db_path=None):

    with get_connection(db_path) as conn:
        return repo.list_evaluation_results(conn, limit)


def get_latest_run(db_path=None):

    with get_connection(db_path) as conn:
        return repo.get_latest_evaluation_result(conn)


def compare_runs(run_a, run_b):
    """Returns the raw numeric deltas between two evaluation_results
    rows. Deliberately does not editorialize ("improved"/"regressed")
    beyond the sign of the number - that judgment call is the
    caller's, not something to assert here."""

    metrics = ["hit_at_1", "hit_at_3", "hit_at_5", "mrr", "groundedness_score"]

    deltas = {}

    for metric in metrics:

        a_value = run_a.get(metric)
        b_value = run_b.get(metric)

        if a_value is None or b_value is None:
            deltas[metric] = None
        else:
            deltas[metric] = b_value - a_value

    return deltas

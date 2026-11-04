import os

# ============================================================
# PATHS
# ============================================================
# Overridable via env var so tests can point at a throwaway DB
# file instead of the real one.
# ============================================================

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BACKEND_DIR)

DB_PATH = os.environ.get(
    "MEDRAG_DB_PATH",
    os.path.join(PROJECT_ROOT, "data", "medrag.db")
)

DOCUMENTS_JSON_PATH = os.path.join(
    PROJECT_ROOT, "data", "vectorstore", "documents.json"
)

EVALUATION_RESULTS_JSON_PATH = os.path.join(
    PROJECT_ROOT, "data", "evaluation_results.json"
)


# ============================================================
# PROJECT METADATA (seeded into project_info on first init)
# ============================================================

PROJECT_NAME = "MedRAG"
PROJECT_DESCRIPTION = (
    "Educational medical question-answering system using "
    "Retrieval-Augmented Generation over a curated medical "
    "knowledge base."
)
PROJECT_VERSION = "0.2.0"

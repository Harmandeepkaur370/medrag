from dataclasses import dataclass, field
from typing import Optional


# ============================================================
# STRUCTURED DATA CLASSES
# ============================================================
# Plain dataclasses rather than pydantic: validation for this
# project is a handful of "is it empty / is it the right type"
# checks done in the service layer, so a full schema-validation
# library is more machinery than the problem needs.
# ============================================================


@dataclass
class SourceItem:
    document_id: Optional[int]
    retrieval_rank: int
    similarity_score: float
    source_name: str
    source_url: str
    original_question: str = ""
    medical_information: str = ""


@dataclass
class PerformanceInfo:
    retrieval_time: float
    generation_time: float
    total_time: float
    retrieved_document_count: int
    embedding_time: Optional[float] = None


@dataclass
class RAGResponse:
    question_id: Optional[int]
    session_id: Optional[int]
    question: str
    answer: str
    sources: list = field(default_factory=list)
    performance: Optional[PerformanceInfo] = None
    status: str = "success"
    created_at: str = ""
    error_message: Optional[str] = None

    def to_dict(self):

        return {
            "question_id": self.question_id,
            "session_id": self.session_id,
            "question": self.question,
            "answer": self.answer,
            "sources": [vars(s) for s in self.sources],
            "similarity_scores": [
                s.similarity_score for s in self.sources
            ],
            "performance": (
                vars(self.performance) if self.performance else None
            ),
            "status": self.status,
            "created_at": self.created_at,
            "error_message": self.error_message
        }

class MedRAGError(Exception):
    """Base class for all backend errors."""


class ValidationError(MedRAGError):
    """Raised when input data fails validation before it reaches the database."""


class NotFoundError(MedRAGError):
    """Raised when a requested record does not exist."""


class RetrievalError(MedRAGError):
    """Raised when the FAISS retrieval step fails."""


class GenerationError(MedRAGError):
    """Raised when the LLM answer-generation step fails."""

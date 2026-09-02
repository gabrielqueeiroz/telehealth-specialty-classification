"""Two-track evidence assembly for request completeness assessment."""

from rag.retrieval.applicability import applicable_criteria, criterion_applies
from rag.retrieval.assemble import assemble_evidence
from rag.retrieval.schema import load_criteria_registry

__all__ = [
    "applicable_criteria",
    "assemble_evidence",
    "criterion_applies",
    "load_criteria_registry",
]

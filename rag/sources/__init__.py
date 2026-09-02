"""Authoritative source registry (Git-reviewed allowlist)."""

from rag.sources.schema import (
    DOCUMENT_TYPES,
    GUIDANCE_ROLES,
    JURISDICTIONS,
    SOURCE_STATUSES,
    SOURCE_TYPES,
    SourceDocument,
    SourceRegistry,
)
from rag.sources.validation import (
    RegistryError,
    acquisition_eligible,
    load_registry,
    validate_registry,
)

__all__ = [
    "DOCUMENT_TYPES",
    "GUIDANCE_ROLES",
    "JURISDICTIONS",
    "SOURCE_STATUSES",
    "SOURCE_TYPES",
    "RegistryError",
    "SourceDocument",
    "SourceRegistry",
    "acquisition_eligible",
    "load_registry",
    "validate_registry",
]

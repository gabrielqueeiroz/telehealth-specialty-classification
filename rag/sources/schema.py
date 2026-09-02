"""Source-registry schema: closed vocabularies and record shapes.

The registry is repository-level governance for official documents, not
application authentication. Authority (who published) is distinct from
jurisdiction (where the guidance applies).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

REGISTRY_VERSION = 1

SOURCE_STATUSES = frozenset({"active", "superseded", "unknown"})
SOURCE_TYPES = frozenset({"official_guidance"})
# Temporal/normative rank for retrieval. Not the same as status:
# complementary 2013 manuals stay status=active but must not override RATC.
GUIDANCE_ROLES = frozenset({"normative", "complementary"})
GUIDANCE_ROLE_RANK = {"normative": 0, "complementary": 1}
DOCUMENT_TYPES = frozenset(
    {
        "manual",
        "protocol",
        "information_model",
        "referral_protocol",
        "teleregulation_protocol",
        "teleconsultation_request_protocol",
        "other_official",
    }
)

# National scope vs Brazilian UF / DF codes (ISO 3166-2:BR without the BR- prefix).
BR_UF_CODES = frozenset(
    {
        "AC",
        "AL",
        "AP",
        "AM",
        "BA",
        "CE",
        "DF",
        "ES",
        "GO",
        "MA",
        "MT",
        "MS",
        "MG",
        "PA",
        "PB",
        "PR",
        "PE",
        "PI",
        "RJ",
        "RN",
        "RS",
        "RO",
        "RR",
        "SC",
        "SP",
        "SE",
        "TO",
    }
)
JURISDICTIONS = frozenset({"BR-national", "SUS-national"}) | BR_UF_CODES

REQUIRED_DOCUMENT_FIELDS = (
    "document_id",
    "title",
    "authority",
    "jurisdiction",
    "source_url",
    "document_type",
    "status",
    "source_type",
    "approved",
)

OPTIONAL_DOCUMENT_FIELDS = (
    "specialty",
    "publication_date",
    "effective_date",
    "retrieved_at",
    "version",
    "supersedes_document_id",
    "notes",
    "sha256",
    "local_path",
    "approved_by",
    "approval_note",
    "approved_at",
    "guidance_role",
)

ALLOWED_DOCUMENT_FIELDS = frozenset(REQUIRED_DOCUMENT_FIELDS + OPTIONAL_DOCUMENT_FIELDS)

DOCUMENT_ID_PATTERN = r"^[a-z][a-z0-9-]*[a-z0-9]$"
ISO_DATE_PATTERN = r"^\d{4}-\d{2}-\d{2}$"
# Year-only is allowed so 2013 manuals are not given a fabricated day.
PUBLICATION_DATE_PATTERN = r"^(\d{4}|\d{4}-\d{2}-\d{2})$"
ISO_DATETIME_PATTERN = r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(Z|[+-]\d{2}:\d{2})?$"
SHA256_PATTERN = r"^[a-fA-F0-9]{64}$"


@dataclass(frozen=True)
class SourceDocument:
    """One official document row in the Git-reviewed registry."""

    document_id: str
    title: str
    authority: str
    jurisdiction: str
    source_url: str
    document_type: str
    status: str
    source_type: str
    approved: bool
    specialty: str | None = None
    publication_date: str | None = None
    effective_date: str | None = None
    retrieved_at: str | None = None
    version: str | None = None
    supersedes_document_id: str | None = None
    notes: str | None = None
    sha256: str | None = None
    local_path: str | None = None
    approved_by: str | None = None
    approval_note: str | None = None
    approved_at: str | None = None
    guidance_role: str | None = None

    @property
    def eligible_for_acquisition(self) -> bool:
        """Local import/parse/index may run only for these rows."""
        return self.approved is True and self.status != "superseded"

    def retrieval_precedence_key(self) -> tuple[int, str, str]:
        """Sort key: normative before complementary, then publication_date, then id.

        Downstream retrieval must use this instead of treating all chunks as equal.
        """
        rank = GUIDANCE_ROLE_RANK.get(self.guidance_role or "", 99)
        return (rank, self.publication_date or "", self.document_id)

    def reingestion_key(self) -> tuple[Any, ...]:
        """Identity used later to detect that a source must be re-ingested.

        A change in canonical URL, publisher ``version``, or file ``sha256``
        (after acquisition) should rebuild chunks and embeddings for this id.
        ``retrieved_at`` is intentionally excluded: a re-download of the same
        bytes must not force a re-index by itself.
        """
        return (
            self.document_id,
            self.source_url,
            self.version,
            self.sha256,
        )


@dataclass(frozen=True)
class SourceRegistry:
    """Validated registry loaded from YAML."""

    registry_version: int
    documents: tuple[SourceDocument, ...]
    path: Path | None = None

    def get(self, document_id: str) -> SourceDocument | None:
        for document in self.documents:
            if document.document_id == document_id:
                return document
        return None

    def acquisition_eligible(self) -> tuple[SourceDocument, ...]:
        return tuple(d for d in self.documents if d.eligible_for_acquisition)

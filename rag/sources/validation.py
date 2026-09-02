"""Parse and validate the official-document source registry.

No network I/O: URL syntax is checked locally. Acquisition is a separate
local-file importer (``python -m rag.acquire``).
"""

from __future__ import annotations

from datetime import date, datetime
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlunparse

import yaml

from rag.sources.schema import (
    ALLOWED_DOCUMENT_FIELDS,
    DOCUMENT_ID_PATTERN,
    DOCUMENT_TYPES,
    GUIDANCE_ROLES,
    ISO_DATE_PATTERN,
    ISO_DATETIME_PATTERN,
    JURISDICTIONS,
    PUBLICATION_DATE_PATTERN,
    REGISTRY_VERSION,
    REQUIRED_DOCUMENT_FIELDS,
    SHA256_PATTERN,
    SOURCE_STATUSES,
    SOURCE_TYPES,
    SourceDocument,
    SourceRegistry,
)

_DOCUMENT_ID_RE = re.compile(DOCUMENT_ID_PATTERN)
_ISO_DATE_RE = re.compile(ISO_DATE_PATTERN)
_PUBLICATION_DATE_RE = re.compile(PUBLICATION_DATE_PATTERN)
_ISO_DATETIME_RE = re.compile(ISO_DATETIME_PATTERN)
_SHA256_RE = re.compile(SHA256_PATTERN)

DEFAULT_REGISTRY_PATH = (
    Path(__file__).resolve().parent / "registry.yaml"
)


class RegistryError(ValueError):
    """One or more registry validation failures."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = list(errors)
        message = "Invalid source registry:\n" + "\n".join(
            f"  - {item}" for item in self.errors
        )
        super().__init__(message)


def canonical_source_url(url: str) -> str:
    """Normalize a URL for duplicate detection (host case, default port, slash)."""
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower()
    if parsed.port and not (
        (parsed.scheme == "https" and parsed.port == 443)
        or (parsed.scheme == "http" and parsed.port == 80)
    ):
        netloc = f"{host}:{parsed.port}"
    else:
        netloc = host
    path = parsed.path.rstrip("/") or ""
    return urlunparse((parsed.scheme.lower(), netloc, path, "", parsed.query, ""))


def acquisition_eligible(registry: SourceRegistry) -> tuple[SourceDocument, ...]:
    """Sources the local acquisition CLI may import."""
    return registry.acquisition_eligible()


def load_registry(path: str | Path | None = None) -> SourceRegistry:
    """Load YAML from disk and validate. Does not fetch ``source_url``."""
    registry_path = Path(path) if path is not None else DEFAULT_REGISTRY_PATH
    raw_text = registry_path.read_text(encoding="utf-8")
    payload = yaml.safe_load(raw_text)
    return validate_registry(payload, path=registry_path)


def validate_registry(
    payload: Any,
    *,
    path: Path | None = None,
) -> SourceRegistry:
    """Validate an in-memory registry mapping (typically from YAML)."""
    errors: list[str] = []
    if not isinstance(payload, dict):
        raise RegistryError(["registry root must be a mapping"])

    unknown_root = sorted(set(payload) - {"registry_version", "documents"})
    if unknown_root:
        errors.append(f"unknown top-level fields: {', '.join(unknown_root)}")

    version = payload.get("registry_version")
    if version != REGISTRY_VERSION:
        errors.append(
            f"registry_version must be {REGISTRY_VERSION}, got {version!r}"
        )

    documents_raw = payload.get("documents")
    if documents_raw is None:
        documents_raw = []
    if not isinstance(documents_raw, list):
        errors.append("documents must be a list")
        raise RegistryError(errors)

    documents: list[SourceDocument] = []
    seen_ids: dict[str, int] = {}
    url_groups: dict[str, list[tuple[int, str | None]]] = {}

    for index, row in enumerate(documents_raw):
        prefix = f"documents[{index}]"
        document, row_errors = _parse_document(row, prefix)
        errors.extend(row_errors)
        if document is None:
            continue
        documents.append(document)
        if document.document_id in seen_ids:
            errors.append(
                f"{prefix}.document_id: duplicate id {document.document_id!r} "
                f"(also documents[{seen_ids[document.document_id]}])"
            )
        else:
            seen_ids[document.document_id] = index
        url_groups.setdefault(canonical_source_url(document.source_url), []).append(
            (index, document.version)
        )

    _check_duplicate_urls(url_groups, errors)
    _check_supersedes(documents, errors)

    if errors:
        raise RegistryError(errors)

    return SourceRegistry(
        registry_version=REGISTRY_VERSION,
        documents=tuple(documents),
        path=path,
    )


def _parse_document(
    row: Any, prefix: str
) -> tuple[SourceDocument | None, list[str]]:
    errors: list[str] = []
    if not isinstance(row, dict):
        return None, [f"{prefix}: each document must be a mapping"]

    unknown = sorted(set(row) - ALLOWED_DOCUMENT_FIELDS)
    if unknown:
        errors.append(f"{prefix}: unknown fields: {', '.join(unknown)}")

    for field in REQUIRED_DOCUMENT_FIELDS:
        if field not in row or row[field] is None or row[field] == "":
            errors.append(f"{prefix}.{field}: required")

    approved = row.get("approved")
    if "approved" in row and not isinstance(approved, bool):
        errors.append(f"{prefix}.approved: must be a boolean")
        approved = False

    document_id = _optional_str(row.get("document_id"))
    if document_id is not None and not _DOCUMENT_ID_RE.match(document_id):
        errors.append(
            f"{prefix}.document_id: must match {DOCUMENT_ID_PATTERN} "
            f"(got {document_id!r})"
        )

    source_url = _optional_str(row.get("source_url"))
    if source_url is not None:
        errors.extend(_validate_url(source_url, prefix))

    status = _optional_str(row.get("status"))
    if status is not None and status not in SOURCE_STATUSES:
        errors.append(
            f"{prefix}.status: must be one of {sorted(SOURCE_STATUSES)} "
            f"(got {status!r})"
        )

    source_type = _optional_str(row.get("source_type"))
    if source_type is not None and source_type not in SOURCE_TYPES:
        errors.append(
            f"{prefix}.source_type: must be one of {sorted(SOURCE_TYPES)} "
            f"(got {source_type!r})"
        )

    document_type = _optional_str(row.get("document_type"))
    if document_type is not None and document_type not in DOCUMENT_TYPES:
        errors.append(
            f"{prefix}.document_type: must be one of {sorted(DOCUMENT_TYPES)} "
            f"(got {document_type!r})"
        )

    jurisdiction = _optional_str(row.get("jurisdiction"))
    if jurisdiction is not None and jurisdiction not in JURISDICTIONS:
        errors.append(
            f"{prefix}.jurisdiction: must be 'BR-national', 'SUS-national', "
            f"or a Brazilian UF/DF code (got {jurisdiction!r})"
        )

    sha256 = _optional_str(row.get("sha256"))
    if sha256 is not None and not _SHA256_RE.match(sha256):
        errors.append(f"{prefix}.sha256: must be 64 hex characters")

    local_path = _optional_str(row.get("local_path"))
    if local_path is not None:
        errors.extend(_validate_local_path(local_path, prefix))

    for date_field in ("effective_date", "approved_at"):
        value = _optional_str(row.get(date_field))
        if value is not None and not _ISO_DATE_RE.match(value):
            errors.append(f"{prefix}.{date_field}: must be YYYY-MM-DD")

    publication_date = _optional_str(row.get("publication_date"))
    if publication_date is not None and not _PUBLICATION_DATE_RE.match(
        publication_date
    ):
        errors.append(
            f"{prefix}.publication_date: must be YYYY or YYYY-MM-DD"
        )

    guidance_role = _optional_str(row.get("guidance_role"))
    if guidance_role is not None and guidance_role not in GUIDANCE_ROLES:
        errors.append(
            f"{prefix}.guidance_role: must be one of {sorted(GUIDANCE_ROLES)} "
            f"(got {guidance_role!r})"
        )

    retrieved_at = _optional_str(row.get("retrieved_at"))
    if retrieved_at is not None and not (
        _ISO_DATE_RE.match(retrieved_at) or _ISO_DATETIME_RE.match(retrieved_at)
    ):
        errors.append(
            f"{prefix}.retrieved_at: must be YYYY-MM-DD or ISO-8601 datetime"
        )

    if approved is True:
        if not _optional_str(row.get("approved_by")):
            errors.append(
                f"{prefix}.approved_by: required when approved is true"
            )

    specialty = _optional_str(row.get("specialty"))
    supersedes = _optional_str(row.get("supersedes_document_id"))
    if document_id is not None and supersedes == document_id:
        errors.append(f"{prefix}.supersedes_document_id: cannot supersede itself")

    if errors:
        return None, errors

    assert document_id is not None
    assert source_url is not None
    assert status is not None
    assert source_type is not None
    assert document_type is not None
    assert jurisdiction is not None

    document = SourceDocument(
        document_id=document_id,
        title=str(row["title"]).strip(),
        authority=str(row["authority"]).strip(),
        jurisdiction=jurisdiction,
        source_url=canonical_source_url(source_url),
        document_type=document_type,
        status=status,
        source_type=source_type,
        approved=bool(approved),
        specialty=specialty,
        publication_date=publication_date,
        effective_date=_optional_str(row.get("effective_date")),
        retrieved_at=retrieved_at,
        version=_optional_str(row.get("version")),
        supersedes_document_id=supersedes,
        notes=_optional_str(row.get("notes")),
        sha256=sha256.lower() if sha256 else None,
        local_path=local_path,
        approved_by=_optional_str(row.get("approved_by")),
        approval_note=_optional_str(row.get("approval_note")),
        approved_at=_optional_str(row.get("approved_at")),
        guidance_role=guidance_role,
    )
    return document, []


def _check_duplicate_urls(
    url_groups: dict[str, list[tuple[int, str | None]]],
    errors: list[str],
) -> None:
    for url, entries in url_groups.items():
        if len(entries) < 2:
            continue
        versions = [version for _, version in entries]
        indexes = [index for index, _ in entries]
        distinct_versions = {v for v in versions if v}
        versioned = (
            all(v is not None for v in versions)
            and len(distinct_versions) == len(versions)
        )
        if not versioned:
            others = ", ".join(f"documents[{i}]" for i in indexes)
            errors.append(
                f"{others}: duplicate canonical source_url {url!r}; "
                "identical URLs are allowed only when each row has a distinct "
                "non-empty version"
            )


def _check_supersedes(
    documents: list[SourceDocument],
    errors: list[str],
) -> None:
    ids = {document.document_id for document in documents}
    for document in documents:
        target = document.supersedes_document_id
        if target and target not in ids:
            errors.append(
                f"document {document.document_id!r}: supersedes_document_id "
                f"{target!r} does not refer to a registered document"
            )


def _validate_url(url: str, prefix: str) -> list[str]:
    parsed = urlparse(url.strip())
    if parsed.scheme != "https":
        return [f"{prefix}.source_url: must be an https URL"]
    if parsed.username or parsed.password:
        return [f"{prefix}.source_url: must not contain userinfo"]
    if not parsed.netloc or not parsed.hostname:
        return [f"{prefix}.source_url: missing host"]
    if "." not in parsed.hostname and parsed.hostname != "localhost":
        return [f"{prefix}.source_url: host looks invalid ({parsed.hostname!r})"]
    return []


def _validate_local_path(local_path: str, prefix: str) -> list[str]:
    errors: list[str] = []
    path = Path(local_path)
    if path.is_absolute() or local_path.startswith("/") or re.match(
        r"^[A-Za-z]:[\\/]", local_path
    ):
        errors.append(f"{prefix}.local_path: must be a relative path")
    if ".." in path.parts:
        errors.append(f"{prefix}.local_path: must not contain '..'")
    if not local_path.replace("\\", "/").startswith("rag/raw/"):
        errors.append(
            f"{prefix}.local_path: must be under rag/raw/ when set "
            "(downloaded files are gitignored)"
        )
    return errors


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return str(value)
    text = str(value).strip()
    return text or None

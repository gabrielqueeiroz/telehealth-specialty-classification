"""Local, allowlisted acquisition of official-document artifacts.

No HTTP. Only registry ``document_id`` values that are acquisition-eligible
may be imported from an explicit local file path.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from rag.sources.schema import SourceDocument, SourceRegistry
from rag.sources.validation import load_registry

PDF_MAGIC = b"%PDF-"
SUPPORTED_SUFFIXES = frozenset({".pdf"})
RAW_DIRNAME = "rag/raw"
ARTIFACT_BASENAME = "source.pdf"
MANIFEST_BASENAME = "manifest.json"


class AcquisitionError(ValueError):
    """Controlled import failed (unknown id, ineligible, conflict, type)."""


@dataclass(frozen=True)
class AcquisitionResult:
    document_id: str
    destination: str
    sha256: str
    size_bytes: int
    source_url: str
    artifact_media_type: str
    status: str
    already_present: bool


def artifact_relpath(document_id: str) -> str:
    return f"{RAW_DIRNAME}/{document_id}/{ARTIFACT_BASENAME}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def import_local_document(
    document_id: str,
    source_file: str | Path,
    *,
    registry: SourceRegistry | None = None,
    registry_path: str | Path | None = None,
    repo_root: str | Path | None = None,
    force: bool = False,
) -> AcquisitionResult:
    """Copy a local PDF into ``rag/raw/<document_id>/source.pdf``.

    Does not fetch ``source_url``. Writes a sidecar manifest next to the
    artifact (gitignored). Refuses to overwrite a different SHA-256 unless
    ``force`` is true.
    """
    root = Path(repo_root) if repo_root is not None else _default_repo_root()
    if registry is None:
        registry = load_registry(registry_path)

    source_path = Path(source_file)
    _reject_network_path(source_file)
    document = _require_eligible(registry, document_id)
    _validate_local_pdf(source_path)

    digest = sha256_file(source_path)
    size_bytes = source_path.stat().st_size
    dest = root / artifact_relpath(document_id)
    dest.parent.mkdir(parents=True, exist_ok=True)

    already = dest.is_file()
    if already:
        existing = sha256_file(dest)
        if existing == digest:
            _write_manifest(
                dest.parent,
                document=document,
                sha256=digest,
                size_bytes=size_bytes,
                source_filename=source_path.name,
            )
            return _result(
                document, dest, digest, size_bytes, already_present=True, status="unchanged"
            )
        if not force:
            raise AcquisitionError(
                f"document {document_id!r}: existing artifact {dest.as_posix()} "
                f"has a different SHA-256; pass force=True to replace"
            )

    dest.write_bytes(source_path.read_bytes())
    _write_manifest(
        dest.parent,
        document=document,
        sha256=digest,
        size_bytes=size_bytes,
        source_filename=source_path.name,
    )
    return _result(
        document,
        dest,
        digest,
        size_bytes,
        already_present=False,
        status="replaced" if already else "imported",
    )


def _require_eligible(registry: SourceRegistry, document_id: str) -> SourceDocument:
    document = registry.get(document_id)
    if document is None:
        raise AcquisitionError(
            f"unknown document_id {document_id!r}; register and approve it first"
        )
    if not document.eligible_for_acquisition:
        raise AcquisitionError(
            f"document {document_id!r} is not eligible for acquisition "
            f"(approved={document.approved}, status={document.status})"
        )
    return document


def _reject_network_path(source_file: str | Path) -> None:
    text = str(source_file).strip()
    if text.lower().startswith(("http://", "https://", "ftp://")):
        raise AcquisitionError(
            "refusing a network URL; pass an explicit local file path"
        )


def _validate_local_pdf(path: Path) -> None:
    if not path.is_file():
        raise AcquisitionError(f"local file not found: {path}")
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise AcquisitionError(
            f"unsupported file type {suffix or '(none)'}; this phase accepts PDF only"
        )
    with path.open("rb") as handle:
        magic = handle.read(len(PDF_MAGIC))
    if magic != PDF_MAGIC:
        raise AcquisitionError(
            f"{path.name} is not a PDF (missing %PDF- magic); "
            "HTML/source_url artifacts must be imported as a verified PDF copy"
        )


def _write_manifest(
    dest_dir: Path,
    *,
    document: SourceDocument,
    sha256: str,
    size_bytes: int,
    source_filename: str,
) -> None:
    payload = {
        "document_id": document.document_id,
        "source_url": document.source_url,
        "guidance_role": document.guidance_role,
        "title": document.title,
        "authority": document.authority,
        "artifact_relpath": artifact_relpath(document.document_id),
        "artifact_media_type": "application/pdf",
        "sha256": sha256,
        "size_bytes": size_bytes,
        "source_filename": source_filename,
        "acquired_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    path = dest_dir / MANIFEST_BASENAME
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _result(
    document: SourceDocument,
    dest: Path,
    sha256: str,
    size_bytes: int,
    *,
    already_present: bool,
    status: str,
) -> AcquisitionResult:
    return AcquisitionResult(
        document_id=document.document_id,
        destination=dest.as_posix(),
        sha256=sha256,
        size_bytes=size_bytes,
        source_url=document.source_url,
        artifact_media_type="application/pdf",
        status=status,
        already_present=already_present,
    )


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]

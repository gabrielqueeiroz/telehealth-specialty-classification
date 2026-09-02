"""Gitignored JSONL chunk artifacts under rag/parsed/.

``chunks.jsonl``: one JSON object per chunk (UTF-8, sorted keys) with
provenance fields required for later citation. ``chunk_summary.json`` holds
counts and length stats for audits. Neither file is committed.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from rag.chunk.types import Chunk, ChunkingResult

PARSED_DIRNAME = "rag/parsed"
CHUNKS_BASENAME = "chunks.jsonl"
SUMMARY_BASENAME = "chunk_summary.json"


def chunk_output_dir(document_id: str, repo_root: Path) -> Path:
    return repo_root / PARSED_DIRNAME / document_id


def write_chunks(
    result: ChunkingResult,
    *,
    repo_root: str | Path | None = None,
) -> Path:
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    dest_dir = chunk_output_dir(result.document_id, root)
    dest_dir.mkdir(parents=True, exist_ok=True)
    jsonl = dest_dir / CHUNKS_BASENAME
    lines = [
        json.dumps(asdict(chunk), ensure_ascii=False, sort_keys=True)
        for chunk in result.chunks
    ]
    jsonl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    lengths = [chunk.char_count for chunk in result.chunks]
    summary = {
        "document_id": result.document_id,
        "config_id": result.config_id,
        "source_pages": result.source_pages,
        "meaningful_pages": result.meaningful_pages,
        "empty_pages_skipped": list(result.empty_pages_skipped),
        "section_count": len(result.sections),
        "chunk_count": len(result.chunks),
        "char_count_min": min(lengths) if lengths else 0,
        "char_count_max": max(lengths) if lengths else 0,
        "char_count_median": _median(lengths),
        "sections_split": sorted(
            {
                chunk.section_path
                for chunk in result.chunks
                if chunk.split_count > 1
            }
        ),
        "exceeds_max_atomic": [
            chunk.chunk_id for chunk in result.chunks if chunk.exceeds_max_atomic
        ],
        "warnings": list(result.warnings),
        "artifact": f"{PARSED_DIRNAME}/{result.document_id}/{CHUNKS_BASENAME}",
    }
    (dest_dir / SUMMARY_BASENAME).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return jsonl


def load_parsed_chunks(
    *,
    repo_root: str | Path | None = None,
    document_ids: tuple[str, ...] | None = None,
) -> tuple[Chunk, ...]:
    """Load gitignored ``chunks.jsonl`` artifacts in deterministic order."""
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    parsed = root / PARSED_DIRNAME
    if not parsed.is_dir():
        return ()
    chunks: list[Chunk] = []
    dirs = sorted(p for p in parsed.iterdir() if p.is_dir())
    if document_ids is not None:
        allowed = set(document_ids)
        dirs = [p for p in dirs if p.name in allowed]
    for dest in dirs:
        jsonl = dest / CHUNKS_BASENAME
        if not jsonl.is_file():
            continue
        for line in jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            chunks.append(_chunk_from_row(json.loads(line)))
    chunks.sort(key=lambda c: (c.document_id, c.chunk_id))
    return tuple(chunks)


def _chunk_from_row(row: dict) -> Chunk:
    return Chunk(
        chunk_id=row["chunk_id"],
        document_id=row["document_id"],
        guidance_role=row.get("guidance_role"),
        title=row["title"],
        authority=row["authority"],
        jurisdiction=row["jurisdiction"],
        source_url=row["source_url"],
        publication_date=row.get("publication_date"),
        page_start=int(row["page_start"]),
        page_end=int(row["page_end"]),
        section=row["section"],
        section_path=row["section_path"],
        text=row["text"],
        char_count=int(row["char_count"]),
        split_index=int(row["split_index"]),
        split_count=int(row["split_count"]),
        exceeds_max_atomic=bool(row["exceeds_max_atomic"]),
        config_id=row["config_id"],
    )


def _median(values: list[int]) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) // 2

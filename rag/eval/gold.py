"""Load and validate the Git-reviewed retrieval gold set."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from rag.chunk.types import Chunk

DEFAULT_GOLD_PATH = Path(__file__).resolve().parent / "retrieval_gold.yaml"
RELEVANCE_LEVELS = frozenset({"primary", "supporting"})
CATEGORIES = frozenset({"ratc_normative", "solicitation", "telerregulation"})


class GoldError(ValueError):
    """Gold YAML is invalid or labels a missing section."""


@dataclass(frozen=True)
class GoldTarget:
    document_id: str
    section_path: str
    relevance: str


@dataclass(frozen=True)
class GoldQuery:
    query_id: str
    query: str
    category: str
    relevant: tuple[GoldTarget, ...]
    notes: str | None = None
    review: bool = False

    def primary(self) -> tuple[GoldTarget, ...]:
        return tuple(t for t in self.relevant if t.relevance == "primary")

    def keys(self, *, primary_only: bool) -> frozenset[tuple[str, str]]:
        targets = self.primary() if primary_only else self.relevant
        return frozenset((t.document_id, t.section_path) for t in targets)


@dataclass(frozen=True)
class GoldSet:
    gold_version: int
    chunking_config_id: str
    queries: tuple[GoldQuery, ...]
    path: Path


def load_gold(path: Path | None = None) -> GoldSet:
    gold_path = path or DEFAULT_GOLD_PATH
    data = yaml.safe_load(gold_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise GoldError("gold file must be a mapping")
    queries_raw = data.get("queries")
    if not isinstance(queries_raw, list) or not queries_raw:
        raise GoldError("gold.queries must be a non-empty list")
    queries: list[GoldQuery] = []
    seen_ids: set[str] = set()
    for i, row in enumerate(queries_raw):
        if not isinstance(row, dict):
            raise GoldError(f"queries[{i}] must be a mapping")
        qid = str(row.get("id") or "").strip()
        if not qid or qid in seen_ids:
            raise GoldError(f"queries[{i}].id missing or duplicate")
        seen_ids.add(qid)
        category = str(row.get("category") or "").strip()
        if category not in CATEGORIES:
            raise GoldError(f"{qid}: unknown category {category!r}")
        text = str(row.get("query") or "").strip()
        if not text:
            raise GoldError(f"{qid}: empty query")
        relevant_raw = row.get("relevant") or []
        if not isinstance(relevant_raw, list) or not relevant_raw:
            raise GoldError(f"{qid}: relevant targets required")
        targets: list[GoldTarget] = []
        for j, target in enumerate(relevant_raw):
            if not isinstance(target, dict):
                raise GoldError(f"{qid}.relevant[{j}] must be a mapping")
            rel = str(target.get("relevance") or "primary")
            if rel not in RELEVANCE_LEVELS:
                raise GoldError(f"{qid}.relevant[{j}].relevance invalid")
            doc = str(target.get("document_id") or "").strip()
            path_label = str(target.get("section_path") or "").strip()
            if not doc or not path_label:
                raise GoldError(f"{qid}.relevant[{j}] needs document_id and section_path")
            targets.append(GoldTarget(doc, path_label, rel))
        if not any(t.relevance == "primary" for t in targets):
            raise GoldError(f"{qid}: at least one primary target is required")
        queries.append(
            GoldQuery(
                query_id=qid,
                query=text,
                category=category,
                relevant=tuple(targets),
                notes=str(row["notes"]).strip() if row.get("notes") else None,
                review=bool(row.get("review", False)),
            )
        )
    return GoldSet(
        gold_version=int(data.get("gold_version") or 1),
        chunking_config_id=str(data.get("chunking_config_id") or ""),
        queries=tuple(queries),
        path=gold_path,
    )


def validate_gold_against_chunks(gold: GoldSet, chunks: tuple[Chunk, ...]) -> None:
    available = {(c.document_id, c.section_path) for c in chunks}
    missing: list[str] = []
    for query in gold.queries:
        for target in query.relevant:
            key = (target.document_id, target.section_path)
            if key not in available:
                missing.append(f"{query.query_id}: {target.document_id} / {target.section_path}")
    if missing:
        raise GoldError(
            "gold labels missing from chunk artifacts:\n  " + "\n  ".join(missing)
        )

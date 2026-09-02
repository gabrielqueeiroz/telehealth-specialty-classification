"""Offline CLI: ``python -m rag.generate --scenario req-vague-case``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rag.chunk.persist import load_parsed_chunks
from rag.eval.generation_run import DEFAULT_ARTIFACT_DIR, persist_artifact
from rag.eval.request_gold import load_request_gold
from rag.generation.client import check_llama_reachable, resolve_llama_url
from rag.generation.generate import run_generation
from rag.generation.schemas import load_generation_config
from rag.index.build import CORPUS_IDS
from rag.packing.schema import load_packing_config
from rag.packing.select_schema import load_selection_config
from rag.packing.tokens import load_qwen_token_counter
from rag.retrieval.schema import load_criteria_registry
from rag.retrieve.lexical import build_lexical_index


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline grounded request-quality generation.")
    parser.add_argument("--scenario", required=True, help="Synthetic fixture id (fields only; not sent to the model).")
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--llama-url", default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--generation-config",
        type=Path,
        default=None,
        help="Generation YAML (default assist_grounded_v1).",
    )
    args = parser.parse_args(argv)
    root = args.repo_root or Path(__file__).resolve().parents[1]
    llama_url = args.llama_url or resolve_llama_url()
    if not check_llama_reachable(llama_url):
        print(f"generate error: llama.cpp not reachable at {llama_url}", file=sys.stderr)
        return 1
    chunks = load_parsed_chunks(repo_root=root, document_ids=CORPUS_IDS)
    if not chunks:
        print("generate error: no parsed chunks; run python -m rag.chunk --all", file=sys.stderr)
        return 1
    gold = load_request_gold()
    scenario = next((row for row in gold.scenarios if row.scenario_id == args.scenario), None)
    if scenario is None:
        print(f"generate error: unknown scenario {args.scenario}", file=sys.stderr)
        return 1
    grounded, run = run_generation(
        scenario.fields,
        chunks=chunks,
        index=build_lexical_index(chunks),
        registry=load_criteria_registry(),
        packing=load_packing_config(),
        selection=load_selection_config(),
        config=load_generation_config(args.generation_config),
        counter=load_qwen_token_counter(),
        llama_url=llama_url,
    )
    payload = {
        "scenario_id": scenario.scenario_id,
        "prompt_version": run.prompt_version,
        "parse_status": run.parse_status,
        "validation": {k: v for k, v in run.validation.items() if k != "normalized"},
        "parsed": run.parsed,
        "latency_ms": run.llama.latency_ms,
        "token_report": run.token_report,
        "citations": run.citations,
        "raw_response": run.llama.content,
        "llama_error": run.llama.error,
    }
    dest = args.output or (root / DEFAULT_ARTIFACT_DIR / f"{scenario.scenario_id}.json")
    persist_artifact(dest, payload)
    print(json.dumps({k: payload[k] for k in payload if k not in {"raw_response", "citations"}}, ensure_ascii=False, indent=2))
    print(f"artifact: {dest}")
    _ = grounded
    return 0 if run.validation.get("ok") and not run.llama.error else 2


if __name__ == "__main__":
    raise SystemExit(main())

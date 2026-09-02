"""Evaluate retrieval: ``python -m rag.eval retrieval``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rag.eval.gold import GoldError
from rag.eval.run import (
    build_comparison,
    evaluate_e5,
    evaluate_hybrid,
    evaluate_lexical,
    hybrid_sensitivity,
    prepare_eval,
)
from rag.retrieve.hybrid import CANDIDATE_DEPTH_DEFAULT, RRF_K_DEFAULT, SENSITIVITY_RRF_K
from rag.retrieve.types import RetrieveConfig


def _round_metrics(block: dict) -> dict:
    out = {}
    for key, value in block.items():
        if isinstance(value, float):
            out[key] = round(value, 4)
        elif isinstance(value, dict):
            out[key] = _round_metrics(value)
        else:
            out[key] = value
    return out


def _public_eval(block: dict, *, include_failures: bool = True) -> dict:
    out = {
        "method": block.get("method"),
        "overall": _round_metrics(block["overall"]),
        "by_category": _round_metrics(block["by_category"]),
    }
    if include_failures:
        out["failures_top3_primary"] = [
            {k: v for k, v in row.items() if k != "hits" or True}
            for row in block["failures_top3_primary"]
        ]
    if "rrf_k" in block:
        out["rrf_k"] = block["rrf_k"]
        out["candidate_depth"] = block["candidate_depth"]
    if "model_id" in block:
        out["model_id"] = block.get("model_id")
        out["model_revision"] = block.get("model_revision")
    return out


def _emit(report: dict, output: Path | None) -> int:
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


def _run_request_retrieval(args, root: Path) -> int:
    from rag.chunk.persist import load_parsed_chunks
    from rag.eval.request_gold import load_request_gold, validate_request_gold_against_chunks
    from rag.eval.request_run import evaluate_request_lexical
    from rag.index.build import CORPUS_IDS

    chunks = load_parsed_chunks(repo_root=root, document_ids=CORPUS_IDS)
    if not chunks:
        print("eval error: no parsed chunks; run python -m rag.chunk --all", file=sys.stderr)
        return 1
    gold = load_request_gold()
    try:
        validate_request_gold_against_chunks(gold, chunks)
    except GoldError as exc:
        print(f"eval error: {exc}", file=sys.stderr)
        return 1
    config = RetrieveConfig(
        top_k=5, front_matter_penalty=args.front_matter_penalty
    )
    policies = ("explicit", "omit") if args.empty_policy == "both" else (args.empty_policy,)
    report: dict = {
        "benchmark": "request_style",
        "gold_version": gold.gold_version,
        "n_scenarios": len(gold.scenarios),
        "chunk_count": len(chunks),
        "retriever": "lexical_tfidf",
        "served_k": 5,
        "default_empty_policy": "explicit",
        "completeness_aux_query": None,
    }
    from rag.eval.request_query import COMPLETENESS_AUX_QUERY

    report["completeness_aux_query"] = COMPLETENESS_AUX_QUERY
    for policy in policies:
        block = evaluate_request_lexical(
            gold, chunks, empty_policy=policy, config=config, completeness_ablation=False
        )
        report[f"lexical_{policy}"] = {
            "overall": _round_metrics(block["overall"]),
            "n_incomplete_coverage_at_5": block["n_incomplete_coverage_at_5"],
            "incomplete_ids": [r["scenario_id"] for r in block["incomplete_coverage_at_5"]],
            "per_scenario": block["per_scenario"],
        }
        if args.ablation_completeness:
            ab = evaluate_request_lexical(
                gold,
                chunks,
                empty_policy=policy,
                config=config,
                completeness_ablation=True,
            )
            report[f"lexical_{policy}_plus_completeness_query"] = {
                "overall": _round_metrics(ab["overall"]),
                "n_incomplete_coverage_at_5": ab["n_incomplete_coverage_at_5"],
                "incomplete_ids": [r["scenario_id"] for r in ab["incomplete_coverage_at_5"]],
                "per_scenario": ab["per_scenario"],
            }
    return _emit(report, args.output)


def _run_evidence_assembly(args, root: Path) -> int:
    from rag.chunk.persist import load_parsed_chunks
    from rag.eval.assembly_run import evaluate_assembly_abc
    from rag.eval.request_gold import load_request_gold, validate_request_gold_against_chunks
    from rag.index.build import CORPUS_IDS
    from rag.retrieval.schema import load_criteria_registry

    chunks = load_parsed_chunks(repo_root=root, document_ids=CORPUS_IDS)
    if not chunks:
        print("eval error: no parsed chunks; run python -m rag.chunk --all", file=sys.stderr)
        return 1
    gold = load_request_gold()
    try:
        validate_request_gold_against_chunks(gold, chunks)
    except GoldError as exc:
        print(f"eval error: {exc}", file=sys.stderr)
        return 1
    registry = load_criteria_registry()
    report = evaluate_assembly_abc(
        gold,
        chunks,
        registry,
        max_evidence_chars=args.max_evidence_chars,
    )
    public = {
        "benchmark": report["benchmark"],
        "gold_version": report["gold_version"],
        "criteria_set_id": report["criteria_set_id"],
        "n_scenarios": report["n_scenarios"],
        "n_criteria": report["n_criteria"],
        "chunk_count": report["chunk_count"],
        "empty_policy": report["empty_policy"],
        "retriever": report["retriever"],
        "max_evidence_chars": report["max_evidence_chars"],
    }
    for variant in ("A", "B", "C"):
        block = report[f"variant_{variant}"]
        public[f"variant_{variant}"] = {
            "track_a_ranked": _round_metrics(block["track_a_ranked"]),
            "before_budget": _round_metrics(block["before_budget"]),
            "after_budget": _round_metrics(block["after_budget"]),
            "context": block["context"],
            "n_incomplete_after_budget": block["n_incomplete_after_budget"],
            "incomplete_ids": block["incomplete_ids"],
            "per_scenario": [
                {
                    "scenario_id": row["scenario_id"],
                    "applicable_criteria": row["applicable_criteria"],
                    "track_a": row["track_a"],
                    "before_budget": {
                        k: row["before_budget"][k]
                        for k in (
                            "coverage",
                            "complete",
                            "n_chunks",
                            "total_chars",
                            "context_pressure",
                        )
                    },
                    "after_budget": {
                        k: row["after_budget"][k]
                        for k in (
                            "coverage",
                            "complete",
                            "n_chunks",
                            "total_chars",
                            "context_pressure",
                        )
                    },
                    "missing_primary_after_budget": row["missing_primary_after_budget"],
                    "evicted_n": len(row["evicted_chunk_ids"]),
                }
                for row in block["per_scenario"]
            ],
        }
    return _emit(public, args.output)


def _run_packing(args, root: Path) -> int:
    from rag.chunk.persist import load_parsed_chunks
    from rag.eval.packing_run import evaluate_packing
    from rag.eval.request_gold import load_request_gold, validate_request_gold_against_chunks
    from rag.index.build import CORPUS_IDS
    from rag.packing.schema import load_packing_config
    from rag.packing.tokens import load_qwen_token_counter
    from rag.retrieval.schema import load_criteria_registry

    chunks = load_parsed_chunks(repo_root=root, document_ids=CORPUS_IDS)
    if not chunks:
        print("eval error: no parsed chunks; run python -m rag.chunk --all", file=sys.stderr)
        return 1
    gold = load_request_gold()
    try:
        validate_request_gold_against_chunks(gold, chunks)
    except GoldError as exc:
        print(f"eval error: {exc}", file=sys.stderr)
        return 1
    registry = load_criteria_registry()
    packing = load_packing_config()
    strategies = None if args.packing_strategy == "all" else (args.packing_strategy,)
    budgets = packing.character_budgets
    if args.budgets:
        budgets = tuple(int(x.strip()) for x in args.budgets.split(",") if x.strip())
    counter = load_qwen_token_counter() if args.token_report else None
    if args.token_report and counter is None:
        print(
            "packing warning: Qwen tokenizer not loaded (no download). "
            "Character metrics only. See requirements-rag-packing-eval.txt.",
            file=sys.stderr,
        )
    report = evaluate_packing(
        gold,
        chunks,
        registry,
        packing,
        strategies=strategies,
        budgets=budgets,
        counter=counter,
    )
    public = {
        "benchmark": report["benchmark"],
        "packing_set_id": report["packing_set_id"],
        "criteria_set_id": report["criteria_set_id"],
        "n_scenarios": report["n_scenarios"],
        "n_primary_labels": report["n_primary_labels"],
        "acquisition": _round_metrics(report["acquisition"]),
        "token_counter": report["token_counter"],
        "scaffold_placeholder_tokens": report["scaffold_placeholder_tokens"],
        "reserved_output_tokens": report["reserved_output_tokens"],
        "generation_context_tokens": report["generation_context_tokens"],
        "runs": [
            {
                "strategy": run["strategy"],
                "max_evidence_chars": run["max_evidence_chars"],
                "overall": _round_metrics(run["overall"]),
                "incomplete_ids": run["incomplete_ids"],
                "per_scenario": run["per_scenario"],
            }
            for run in report["runs"]
        ],
    }
    return _emit(public, args.output)


def _run_context_selection(args, root: Path) -> int:
    from rag.chunk.persist import load_parsed_chunks
    from rag.eval.request_gold import load_request_gold, validate_request_gold_against_chunks
    from rag.eval.selection_run import evaluate_context_selection
    from rag.index.build import CORPUS_IDS
    from rag.packing.schema import load_packing_config
    from rag.packing.select_schema import load_selection_config
    from rag.packing.tokens import load_qwen_token_counter
    from rag.retrieval.schema import load_criteria_registry

    chunks = load_parsed_chunks(repo_root=root, document_ids=CORPUS_IDS)
    if not chunks:
        print("eval error: no parsed chunks; run python -m rag.chunk --all", file=sys.stderr)
        return 1
    gold = load_request_gold()
    try:
        validate_request_gold_against_chunks(gold, chunks)
    except GoldError as exc:
        print(f"eval error: {exc}", file=sys.stderr)
        return 1
    registry = load_criteria_registry()
    packing = load_packing_config()
    selection = load_selection_config()
    budgets = selection.character_budgets
    if args.budgets:
        budgets = tuple(int(x.strip()) for x in args.budgets.split(",") if x.strip())
    counter = load_qwen_token_counter() if args.token_report else None
    if args.token_report and counter is None:
        print(
            "selection warning: Qwen tokenizer not loaded (no download). "
            "Character metrics only. See requirements-rag-packing-eval.txt.",
            file=sys.stderr,
        )
    report = evaluate_context_selection(
        gold,
        chunks,
        registry,
        packing,
        selection,
        budgets=budgets,
        counter=counter,
    )
    public = {
        "benchmark": report["benchmark"],
        "selection_set_id": report["selection_set_id"],
        "packing_set_id": report["packing_set_id"],
        "criteria_set_id": report["criteria_set_id"],
        "responsibilities_set_id": report["responsibilities_set_id"],
        "n_scenarios": report["n_scenarios"],
        "n_primary_labels": report["n_primary_labels"],
        "acquisition": _round_metrics(report["acquisition"]),
        "gold_includes_anexo_i_art3": report["gold_includes_anexo_i_art3"],
        "token_counter": report["token_counter"],
        "scaffold_placeholder_tokens": report["scaffold_placeholder_tokens"],
        "reserved_output_tokens": report["reserved_output_tokens"],
        "generation_context_tokens": report["generation_context_tokens"],
        "nested_budget_diagnostics": [
            {
                "from_budget": row["from_budget"],
                "to_budget": row["to_budget"],
                "n_subset_monotonic": row["n_subset_monotonic"],
                "n_scenarios": row["n_scenarios"],
                "n_replacements": row["n_replacements"],
                "replacements": [
                    {
                        "scenario_id": item["scenario_id"],
                        "removed_sections": item["removed_sections"],
                        "added_sections": item["added_sections"],
                    }
                    for item in row["replacements"]
                ],
            }
            for row in report["nested_budget_diagnostics"]
        ],
        "runs": [
            {
                "strategy": run["strategy"],
                "max_evidence_chars": run["max_evidence_chars"],
                "overall": _round_metrics(run["overall"]),
                "incomplete_ids": run["incomplete_ids"],
                "per_scenario": [
                    {
                        k: row[k]
                        for k in row
                        if k not in {"units", "generation_policy_units"}
                    }
                    for row in run["per_scenario"]
                ],
            }
            for run in report["runs"]
        ],
    }
    return _emit(public, args.output)


def _run_token_budget(args, root: Path) -> int:
    from rag.eval.token_budget_run import evaluate_token_budget

    try:
        report = evaluate_token_budget(repo_root=root)
    except Exception as exc:  # noqa: BLE001
        print(f"eval error: {exc}", file=sys.stderr)
        return 1
    public = {
        "benchmark": report["benchmark"],
        "prompt_version": report["prompt_version"],
        "selection_mode": report["selection_mode"],
        "safety_margin_tokens": report["safety_margin_tokens"],
        "reserved_output_tokens": report["reserved_output_tokens"],
        "generation_context_tokens": report["generation_context_tokens"],
        "character_budget_baseline": {
            k: report["character_budget_baseline"][k]
            for k in (
                "max_chars",
                "mean_packed_coverage",
                "complete_scenario_rate",
                "mean_acquired_coverage",
                "mean_active_criterion_coverage",
            )
        },
        "character_budget_per_scenario": report["character_budget_baseline"]["per_scenario"],
        "variants": report["variants"],
        "chosen_variant_id": report["chosen_variant_id"],
        "all_eighteen_fit": report["all_eighteen_fit"],
    }
    return _emit(public, args.output)


def _run_generation(args, root: Path) -> int:
    from rag.eval.generation_run import evaluate_generation, rescore_artifact_dir
    from rag.generation.client import check_llama_reachable, resolve_llama_url

    if args.rescore_dir:
        report = rescore_artifact_dir(Path(args.rescore_dir))
        return _emit(
            {
                "benchmark": report["benchmark"],
                "n_scenarios": report["n_scenarios"],
                "task": _round_metrics(report["task"]),
                "artifact_dir": report["artifact_dir"],
                "per_scenario": report["per_scenario"],
            },
            args.output,
        )

    llama_url = args.llama_url or resolve_llama_url()
    if not check_llama_reachable(llama_url):
        print(f"eval error: llama.cpp not reachable at {llama_url}", file=sys.stderr)
        return 1
    try:
        report = evaluate_generation(
            repo_root=root,
            llama_url=llama_url,
            config_path=args.generation_config,
            artifact_dir=args.artifact_dir,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"eval error: {exc}", file=sys.stderr)
        return 1
    public = {
        "benchmark": report["benchmark"],
        "prompt_version": report["prompt_version"],
        "model_id": report["model_id"],
        "quantization": report["quantization"],
        "n_scenarios": report["n_scenarios"],
        "mechanical": _round_metrics(report["mechanical"]) if report.get("mechanical") else {},
        "task": _round_metrics(report["task"]) if report.get("task") else {},
        "failure_taxonomy": report["failure_taxonomy"],
        "artifact_dir": report["artifact_dir"],
        "per_scenario": report["per_scenario"],
    }
    if report.get("generation_skipped"):
        public["generation_skipped"] = True
        public["skip_reason"] = report.get("skip_reason")
        public["n_preflight_ok"] = report.get("n_preflight_ok")
    return _emit(public, args.output)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Frozen gold-set retrieval evaluation (development benchmark)."
    )
    parser.add_argument(
        "command",
        choices=(
            "retrieval",
            "request-retrieval",
            "evidence-assembly",
            "packing",
            "context-selection",
            "generation",
            "token-budget",
        ),
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--skip-e5", action="store_true")
    parser.add_argument("--front-matter-penalty", type=float, default=0.08)
    parser.add_argument("--rrf-k", type=int, default=RRF_K_DEFAULT)
    parser.add_argument("--candidate-depth", type=int, default=CANDIDATE_DEPTH_DEFAULT)
    parser.add_argument(
        "--empty-policy",
        choices=("explicit", "omit", "both"),
        default="both",
        help="Request-style empty-field policy (request-retrieval only).",
    )
    parser.add_argument(
        "--ablation-completeness",
        action="store_true",
        default=True,
        help="Also run the generic completeness-query diagnostic (request-retrieval).",
    )
    parser.add_argument(
        "--no-ablation-completeness",
        action="store_false",
        dest="ablation_completeness",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write UTF-8 JSON here (avoids Windows console redirection encoding).",
    )
    parser.add_argument(
        "--max-evidence-chars",
        type=int,
        default=None,
        help="Character budget for assembled evidence (evidence-assembly only).",
    )
    parser.add_argument(
        "--packing-strategy",
        choices=("all", "naive_prefix", "criterion_whole_chunk", "criterion_evidence_unit"),
        default="all",
        help="Packing strategy (packing command).",
    )
    parser.add_argument(
        "--budgets",
        type=str,
        default=None,
        help="Comma-separated character budgets (packing). Default: frozen packing_v1 list.",
    )
    parser.add_argument(
        "--token-report",
        action="store_true",
        help="Count Qwen2.5 tokens from a local tokenizer.json (no download).",
    )
    parser.add_argument(
        "--llama-url",
        type=str,
        default=None,
        help="llama.cpp URL for offline generation eval.",
    )
    parser.add_argument(
        "--generation-config",
        type=Path,
        default=None,
        help="Generation YAML (default: rag/generation/config.yaml, assist_grounded_v1).",
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=None,
        help="Directory for per-scenario generation diagnostics (gitignored).",
    )
    parser.add_argument(
        "--rescore-dir",
        type=Path,
        default=None,
        help="Recompute generation task metrics from saved artifacts (no model).",
    )
    args = parser.parse_args(argv)
    root = args.repo_root or Path(__file__).resolve().parents[2]
    if args.command == "request-retrieval":
        return _run_request_retrieval(args, root)
    if args.command == "evidence-assembly":
        return _run_evidence_assembly(args, root)
    if args.command == "packing":
        return _run_packing(args, root)
    if args.command == "context-selection":
        return _run_context_selection(args, root)
    if args.command == "generation":
        return _run_generation(args, root)
    if args.command == "token-budget":
        return _run_token_budget(args, root)
    try:
        gold, chunks = prepare_eval(root)
    except GoldError as exc:
        print(f"eval error: {exc}", file=sys.stderr)
        return 1
    depth = args.candidate_depth
    # Retrieve a candidate-depth list so rank tables can report 1..depth.
    # Official Recall@k / MRR still use the served top-5 prefix.
    deep_config = RetrieveConfig(
        top_k=depth,
        front_matter_penalty=args.front_matter_penalty,
        rrf_k=args.rrf_k,
        candidate_depth=depth,
    )
    report: dict = {
        "gold_version": gold.gold_version,
        "n_queries": len(gold.queries),
        "chunk_count": len(chunks),
        "frozen_gold": True,
        "served_k": 5,
        "candidate_depth": depth,
        "rrf_k": args.rrf_k,
    }
    lexical = evaluate_lexical(chunks, gold, deep_config)
    report["lexical"] = _public_eval(lexical)
    if args.skip_e5:
        payload = json.dumps(report, ensure_ascii=False, indent=2)
        if args.output is not None:
            args.output.write_text(payload + "\n", encoding="utf-8")
        print(payload)
        return 0
    try:
        from rag.embed.encoder import E5Encoder

        encoder = E5Encoder()
        e5 = evaluate_e5(
            repo_root=root,
            chunks=chunks,
            gold=gold,
            encoder=encoder,
            config=deep_config,
        )
        hybrid_config = RetrieveConfig(
            top_k=depth,
            front_matter_penalty=args.front_matter_penalty,
            rrf_k=args.rrf_k,
            candidate_depth=depth,
        )
        hybrid = evaluate_hybrid(
            gold,
            lexical_index=lexical["lexical_index"],
            encoder=encoder,
            vectors=e5["vectors"],
            chunks=e5["index_chunks"],
            config=hybrid_config,
        )
        report["e5"] = _public_eval(e5)
        report["hybrid"] = _public_eval(hybrid)
        report["rrf_sensitivity"] = [
            _round_metrics(row)
            for row in hybrid_sensitivity(
                gold,
                lexical_hits=lexical["hits_by_id"],
                e5_hits=e5["hits_by_id"],
                rrf_ks=SENSITIVITY_RRF_K,
                top_k=depth,
            )
        ]
        report["comparison"] = build_comparison(
            gold,
            chunks=chunks,
            lexical=lexical,
            e5=e5,
            hybrid=hybrid,
            candidate_depth=depth,
        )
    except Exception as exc:  # noqa: BLE001 — CLI must surface missing index/model
        print(f"eval error (e5/hybrid): {exc}", file=sys.stderr)
        return 1
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

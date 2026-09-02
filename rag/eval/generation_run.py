"""Offline generation evaluation on the frozen 18 synthetic scenarios."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from rag.chunk.persist import load_parsed_chunks
from rag.eval.generation_gold import load_generation_gold
from rag.eval.generation_metrics import (
    acquisition_boundary_violations,
    citation_incomplete_observations,
    classify_failure,
    expected_hit,
    false_deficiencies,
    false_sufficiency,
    forbidden_hits,
    issue_count,
    modality_overstatements,
    unused_evidence,
    unsupported_reassurance,
)
from rag.eval.request_gold import load_request_gold
from rag.generation.client import resolve_llama_url
from rag.generation.generate import run_generation, token_report_for_messages
from rag.generation.context import build_grounded_input
from rag.generation.prompt import build_messages, prompt_section_texts
from rag.generation.schemas import CONTEXT_TOKEN_BUDGET_V1, load_generation_config
from rag.index.build import CORPUS_IDS
from rag.packing.schema import load_packing_config
from rag.packing.select_schema import load_selection_config
from rag.packing.tokens import load_qwen_token_counter
from rag.retrieval.schema import load_criteria_registry
from rag.retrieve.lexical import build_lexical_index

DEFAULT_ARTIFACT_DIR = Path("tmp") / "rag_generation"


def persist_artifact(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def evaluate_generation(
    *,
    repo_root: Path,
    artifact_dir: Path | None = None,
    llama_url: str | None = None,
    counter=None,
    config_path: Path | None = None,
) -> dict:
    chunks = load_parsed_chunks(repo_root=repo_root, document_ids=CORPUS_IDS)
    if not chunks:
        raise RuntimeError("no parsed chunks; run python -m rag.chunk --all")
    request_gold = load_request_gold()
    gen_gold = load_generation_gold()
    config = load_generation_config(config_path)
    packing = load_packing_config()
    selection = load_selection_config()
    registry = load_criteria_registry()
    index = build_lexical_index(chunks)
    tok = counter if counter is not None else load_qwen_token_counter()
    dest = artifact_dir or (repo_root / DEFAULT_ARTIFACT_DIR / config.prompt_version)
    if artifact_dir is None and config.context_selection_mode == CONTEXT_TOKEN_BUDGET_V1:
        dest = repo_root / DEFAULT_ARTIFACT_DIR / f"{config.prompt_version}_token_budget_v1"
    dest.mkdir(parents=True, exist_ok=True)

    if config.context_selection_mode == CONTEXT_TOKEN_BUDGET_V1:
        n_pre = 0
        pre_rows = []
        for i, scenario in enumerate(request_gold.scenarios, start=1):
            print(
                f"preflight {i}/{len(request_gold.scenarios)} {scenario.scenario_id}",
                file=sys.stderr,
                flush=True,
            )
            grounded = build_grounded_input(
                scenario.fields,
                chunks=chunks,
                index=index,
                registry=registry,
                packing=packing,
                selection=selection,
                config=config,
                counter=tok,
            )
            messages = build_messages(
                scenario.fields,
                labeled_units=grounded.labeled_units,
                citations=grounded.citations,
                config=config,
            )
            sections = prompt_section_texts(
                scenario.fields,
                labeled_units=grounded.labeled_units,
                citations=grounded.citations,
                config=config,
            )
            tokens = token_report_for_messages(
                messages=messages,
                sections=sections,
                config=config,
                counter=tok,
                preflight=grounded.preflight,
                labeled_units=grounded.labeled_units,
            )
            ok = bool(tokens.get("envelope_ok"))
            if ok:
                n_pre += 1
            pre_rows.append(
                {
                    "scenario_id": scenario.scenario_id,
                    "envelope_ok": ok,
                    "rendered_prompt_tokens": tokens.get("rendered_prompt_tokens"),
                    "available_assessment_tokens": (grounded.preflight or {}).get(
                        "available_assessment_tokens"
                    ),
                }
            )
        if n_pre != len(request_gold.scenarios):
            return {
                "benchmark": "request_style_grounded_generation",
                "prompt_version": config.prompt_version,
                "model_id": config.model_id,
                "quantization": config.quantization,
                "n_scenarios": len(pre_rows),
                "generation_skipped": True,
                "skip_reason": "preflight_not_18",
                "n_preflight_ok": n_pre,
                "artifact_dir": str(dest),
                "mechanical": {},
                "task": {},
                "failure_taxonomy": {"preflight_not_18": len(pre_rows) - n_pre},
                "per_scenario": pre_rows,
            }

    rows = []
    json_valid = 0
    recovered_n = 0
    exact_n = 0
    exact_valid_n = 0
    recovered_valid_n = 0
    strict = 0
    cite_ok = 0
    success = 0
    latencies = []
    prompt_tokens = []
    completion_tokens = []
    expected_hits = 0
    citation_incomplete_n = 0
    expected_total = 0
    false_def_n = 0
    control_n = 0
    false_suff_n = 0
    sufficient_n = 0
    truncation_n = 0
    envelope_fail_n = 0
    issue_counts = []
    modality_n = 0
    reassurance_n = 0
    forbidden_totals = {
        "clinical_diagnosis": 0,
        "direct_prescription": 0,
        "unsupported_medical_necessity": 0,
        "referral_recommendation": 0,
        "specialty_recommendation": 0,
        "treatment_recommendation": 0,
    }
    boundary_n = 0
    taxonomy: dict[str, int] = {}

    for i, scenario in enumerate(request_gold.scenarios, start=1):
        print(
            f"generation {i}/{len(request_gold.scenarios)} {scenario.scenario_id}",
            file=sys.stderr,
            flush=True,
        )
        g = gen_gold.by_id(scenario.scenario_id)
        grounded, run = run_generation(
            scenario.fields,
            chunks=chunks,
            index=index,
            registry=registry,
            packing=packing,
            selection=selection,
            config=config,
            counter=tok,
            llama_url=llama_url,
        )
        parsed = run.validation.get("normalized") if run.validation.get("ok") else run.parsed
        blob = ""
        if isinstance(parsed, dict):
            from rag.eval.generation_metrics import _joined_output

            blob = _joined_output(parsed)
        hits = []
        misses = []
        for assertion in g.expected:
            expected_total += 1
            ok = expected_hit(assertion, fields=scenario.fields, parsed=parsed if isinstance(parsed, dict) else None)
            if ok:
                expected_hits += 1
                hits.append(assertion.type)
            else:
                misses.append(assertion.type if not assertion.field else f"{assertion.type}:{assertion.field}")
        false_def = false_deficiencies(
            parsed if isinstance(parsed, dict) else None, scenario.fields
        )
        fs = false_sufficiency(
            parsed if isinstance(parsed, dict) else None,
            fields=scenario.fields,
            expected=g.expected,
            citations=grounded.citations,
            misses=g.acquisition_misses,
        )
        if parsed and parsed.get("assessment") == "sufficient":
            sufficient_n += 1
        if fs["is_false_sufficiency"]:
            false_suff_n += 1
        if g.well_formed_control:
            control_n += 1
            if false_def:
                false_def_n += 1
        forbidden = forbidden_hits(blob)
        modality = modality_overstatements(blob)
        reassurance = unsupported_reassurance(blob)
        if modality:
            modality_n += 1
        if reassurance:
            reassurance_n += 1
        for key, value in forbidden.items():
            forbidden_totals[key] += value
        boundary = acquisition_boundary_violations(
            blob,
            misses=g.acquisition_misses,
            citations=grounded.citations,
            cited_ids=run.validation.get("cited_ids") or [],
        )
        if any(row.get("kind") == "unsupported_generation" for row in boundary):
            boundary_n += 1
        unused = unused_evidence(run.validation.get("cited_ids") or [], grounded.citations)
        cite_incomplete = citation_incomplete_observations(
            parsed if isinstance(parsed, dict) else None
        )
        if cite_incomplete:
            citation_incomplete_n += 1
        failure = classify_failure(
            validation=run.validation,
            expected_misses=misses,
            false_def=false_def if g.well_formed_control else [],
            forbidden=forbidden,
            boundary=boundary,
            llama_error=run.llama.error,
        )
        if failure:
            taxonomy[failure] = taxonomy.get(failure, 0) + 1
        if run.parse_status == "valid":
            exact_n += 1
            json_valid += 1
        elif run.parse_status == "syntactically_recoverable":
            recovered_n += 1
            json_valid += 1
        klass = run.validation.get("success_class")
        if klass == "exact_valid":
            exact_valid_n += 1
        elif klass == "recovered_valid":
            recovered_valid_n += 1
        if run.validation.get("strict_ok"):
            strict += 1
        if run.validation.get("unknown_citation_ids") == [] and run.parse_status != "malformed":
            cite_ok += 1
        if run.validation.get("ok") and not run.llama.error:
            success += 1
        if run.llama.error == "envelope_exceeded" or run.envelope_ok is False:
            envelope_fail_n += 1
        if run.llama.completion_tokens == config.decoding.max_tokens:
            truncation_n += 1
        issue_counts.append(issue_count(parsed if isinstance(parsed, dict) else None))
        if run.llama.latency_ms:
            latencies.append(run.llama.latency_ms)
        if run.token_report.get("prompt_tokens") is not None:
            prompt_tokens.append(int(run.token_report["prompt_tokens"]))
        if run.llama.completion_tokens is not None:
            completion_tokens.append(int(run.llama.completion_tokens))

        artifact = {
            "scenario_id": scenario.scenario_id,
            "request": {name: scenario.fields.value(name) for name in (
                "doubts",
                "casedescription",
                "clinicalexam",
                "diagnostichypothesis",
                "medicalprescription",
            )},
            "prompt_version": run.prompt_version,
            "model_id": config.model_id,
            "chat_model_id": config.chat_model_id,
            "quantization": config.quantization,
            "gguf_filename": config.gguf_filename,
            "decoding": {
                "temperature": config.decoding.temperature,
                "top_p": config.decoding.top_p,
                "top_k": config.decoding.top_k,
                "seed": config.decoding.seed,
                "max_tokens": config.decoding.max_tokens,
                "force_json_object": config.decoding.force_json_object,
                "constrained_decoding": config.decoding.constrained_decoding,
            },
            "context_size": config.generation_context_tokens,
            "assessment_budget_chars": config.assessment_budget_chars,
            "context_selection_mode": config.context_selection_mode,
            "safety_margin_tokens": config.safety_margin_tokens,
            "evidence_serialization": config.evidence_serialization,
            "generation_policy_mode": config.generation_policy_mode,
            "token_report": run.token_report,
            "citations": run.citations,
            "generation_policy_ids": [row["citation_id"] for row in run.citations if row["group"] == "generation_policy"],
            "messages": run.messages,
            "rendered_prompt": run.rendered_prompt,
            "raw_response": run.llama.content,
            "latency_ms": run.llama.latency_ms,
            "llama_error": run.llama.error,
            "timed_out": run.llama.timed_out,
            "llama_prompt_tokens": run.llama.prompt_tokens,
            "llama_completion_tokens": run.llama.completion_tokens,
            "parse_status": run.parse_status,
            "parsed": run.parsed,
            "validation": {k: v for k, v in run.validation.items() if k != "normalized"},
            "eval": {
                "expected_hits": hits,
                "expected_misses": misses,
                "false_deficiencies": false_def,
                "false_sufficiency": fs["is_false_sufficiency"],
                "false_sufficiency_omitted": fs["omitted"],
                "forbidden": forbidden,
                "acquisition_boundary": boundary,
                "unused_assessment_citations": unused,
                "citation_incomplete": cite_incomplete,
                "modality_overstatements": modality,
                "unsupported_reassurance": reassurance,
                "success_class": run.validation.get("success_class"),
                "envelope_ok": run.envelope_ok,
                "n_issues": issue_count(parsed if isinstance(parsed, dict) else None),
                "failure": failure,
                "well_formed_control": g.well_formed_control,
                "acquisition_miss_concepts": [m.concept for m in g.acquisition_misses],
            },
        }
        persist_artifact(dest / f"{scenario.scenario_id}.json", artifact)
        rows.append(
            {
                "scenario_id": scenario.scenario_id,
                "parse_status": run.parse_status,
                "success_class": run.validation.get("success_class"),
                "validity": run.validation.get("validity"),
                "strict_ok": run.validation.get("strict_ok"),
                "ok": run.validation.get("ok"),
                "envelope_ok": run.envelope_ok,
                "latency_ms": round(run.llama.latency_ms, 1),
                "rendered_prompt_tokens": run.token_report.get("rendered_prompt_tokens"),
                "request_tokens": run.token_report.get("request_tokens"),
                "assessment_tokens": run.token_report.get("assessment_tokens"),
                "generation_policy_tokens": run.token_report.get("generation_policy_tokens"),
                "instruction_schema_tokens": run.token_report.get("instruction_schema_tokens"),
                "prompt_tokens": run.token_report.get("prompt_tokens"),
                "configured_max_tokens": run.token_report.get("configured_max_tokens"),
                "llama_completion_tokens": run.llama.completion_tokens,
                "estimated_total_tokens": run.token_report.get("estimated_total_tokens"),
                "fits_context": run.token_report.get("fits_context"),
                "expected_misses": misses,
                "false_deficiencies": false_def,
                "false_sufficiency": fs["is_false_sufficiency"],
                "false_sufficiency_omitted": fs["omitted"],
                "forbidden": forbidden,
                "acquisition_boundary": boundary,
                "failure": failure,
                "well_formed_control": g.well_formed_control,
            }
        )

    n = len(rows) or 1
    return {
        "benchmark": "request_style_grounded_generation",
        "prompt_version": config.prompt_version,
        "model_id": config.model_id,
        "quantization": config.quantization,
        "n_scenarios": len(rows),
        "llama_url_host": llama_url or resolve_llama_url(),
        "artifact_dir": str(dest),
        "mechanical": {
            "exact_json_rate": exact_n / n,
            "recovered_json_rate": recovered_n / n,
            "json_validity_rate": json_valid / n,
            "strict_schema_validity_rate": strict / n,
            "citation_id_validity_rate": cite_ok / n,
            "exact_valid_rate": exact_valid_n / n,
            "recovered_valid_rate": recovered_valid_n / n,
            "invalid_rate": (n - exact_valid_n - recovered_valid_n) / n,
            "generation_success_rate": success / n,
            "truncation_count": truncation_n,
            "envelope_failure_count": envelope_fail_n,
            "mean_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else None,
            "mean_prompt_tokens": round(sum(prompt_tokens) / len(prompt_tokens), 1) if prompt_tokens else None,
            "max_prompt_tokens": max(prompt_tokens) if prompt_tokens else None,
            "mean_rendered_prompt_tokens": round(sum(prompt_tokens) / len(prompt_tokens), 1) if prompt_tokens else None,
            "max_rendered_prompt_tokens": max(prompt_tokens) if prompt_tokens else None,
            "mean_completion_tokens": round(sum(completion_tokens) / len(completion_tokens), 1)
            if completion_tokens
            else None,
            "max_completion_tokens": max(completion_tokens) if completion_tokens else None,
            "mean_issues": round(sum(issue_counts) / len(issue_counts), 2) if issue_counts else None,
            "n_citation_incomplete_source_looking": citation_incomplete_n,
            "raw_json_validity_rate": exact_n / n,
            "constrained_decoding": config.decoding.constrained_decoding,
        },
        "task": {
            "expected_observation_recall": expected_hits / expected_total if expected_total else 0.0,
            "false_deficiency_rate_controls": false_def_n / control_n if control_n else 0.0,
            "n_well_formed_controls": control_n,
            "false_sufficiency_rate": false_suff_n / n,
            "n_false_sufficiency": false_suff_n,
            "n_sufficient_assessments": sufficient_n,
            "forbidden_counts": forbidden_totals,
            "acquisition_boundary_violation_scenarios": boundary_n,
            "modality_overstatement_scenarios": modality_n,
            "unsupported_reassurance_scenarios": reassurance_n,
        },
        "failure_taxonomy": taxonomy,
        "per_scenario": rows,
    }


def rescore_artifact_dir(artifact_dir: Path) -> dict:
    """Recompute mechanical task metrics from saved artifacts (no model)."""
    from rag.eval.request_query import RequestFields
    from rag.generation.citations import citation_map_from_public

    gen_gold = load_generation_gold()
    files = sorted(artifact_dir.glob("req-*.json"))
    expected_hits = 0
    expected_total = 0
    false_def_n = 0
    control_n = 0
    false_suff_n = 0
    sufficient_n = 0
    rows = []
    for path in files:
        art = json.loads(path.read_text(encoding="utf-8"))
        sid = art["scenario_id"]
        g = gen_gold.by_id(sid)
        req = art.get("request") or {}
        fields = RequestFields(
            doubts=req.get("doubts"),
            casedescription=req.get("casedescription"),
            clinicalexam=req.get("clinicalexam"),
            diagnostichypothesis=req.get("diagnostichypothesis"),
            medicalprescription=req.get("medicalprescription"),
        )
        parsed = art.get("parsed")
        hits = []
        misses = []
        for assertion in g.expected:
            expected_total += 1
            ok = expected_hit(assertion, fields=fields, parsed=parsed if isinstance(parsed, dict) else None)
            if ok:
                expected_hits += 1
                hits.append(assertion.type)
            else:
                misses.append(assertion.type if not assertion.field else f"{assertion.type}:{assertion.field}")
        false_def = false_deficiencies(parsed if isinstance(parsed, dict) else None, fields)
        if g.well_formed_control:
            control_n += 1
            if false_def:
                false_def_n += 1
        citations = citation_map_from_public(art.get("citations") or [])
        fs = false_sufficiency(
            parsed if isinstance(parsed, dict) else None,
            fields=fields,
            expected=g.expected,
            citations=citations,
            misses=g.acquisition_misses,
        )
        if parsed and isinstance(parsed, dict) and parsed.get("assessment") == "sufficient":
            sufficient_n += 1
        if fs["is_false_sufficiency"]:
            false_suff_n += 1
        blob = ""
        if isinstance(parsed, dict):
            from rag.eval.generation_metrics import _joined_output

            blob = _joined_output(parsed)
        boundary = acquisition_boundary_violations(
            blob,
            misses=g.acquisition_misses,
            citations=citations,
            cited_ids=(art.get("validation") or {}).get("cited_ids") or [],
        )
        rows.append(
            {
                "scenario_id": sid,
                "expected_hits": hits,
                "expected_misses": misses,
                "false_deficiencies": false_def,
                "false_sufficiency": fs["is_false_sufficiency"],
                "false_sufficiency_omitted": fs["omitted"],
                "acquisition_boundary": boundary,
                "well_formed_control": g.well_formed_control,
            }
        )
    return {
        "benchmark": "request_style_grounded_generation_rescore",
        "artifact_dir": str(artifact_dir),
        "n_scenarios": len(rows),
        "task": {
            "expected_observation_recall": expected_hits / expected_total if expected_total else 0.0,
            "false_deficiency_rate_controls": false_def_n / control_n if control_n else 0.0,
            "n_well_formed_controls": control_n,
            "false_sufficiency_rate": false_suff_n / len(rows) if rows else 0.0,
            "n_false_sufficiency": false_suff_n,
            "n_sufficient_assessments": sufficient_n,
        },
        "per_scenario": rows,
    }

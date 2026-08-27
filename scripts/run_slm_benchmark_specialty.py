"""
Benchmark SLM — classificacao de especialidade (primary_text -> 1 de 19 rotulos).

Fases (config: teleconsultations/slm_benchmark_specialty_config.json):
  phase1_screening — 120 casos x 5 runs, T=0.2 (triagem multi-modelo)
  phase2_deep_dive — 50 casos x 10 runs, T=0.7 (dois finalistas; metricas supervisionadas)

Saida padrao:
  teleconsultations/processed/experiments/slm_benchmark_specialty/runs/<phase>/<run_id>/

Uso:
  python scripts/run_slm_benchmark_specialty.py --phase phase1_screening --prepare-only
  python scripts/run_slm_benchmark_specialty.py --phase phase1_screening --models qwen2.5_3b_q4
  python scripts/run_slm_benchmark_specialty.py --phase phase2_deep_dive --models qwen2.5_3b_q4,phi3.5_mini_q4
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.run_slm_benchmark_v2_stable import (  # noqa: E402
    _call_llama_cpp,
    _gpu_mem_used_mb,
    _process_ram_mb,
    build_sample_export,
    load_v2_stable_cohort,
    specialty_distribution_table,
    stratified_sample,
)
from teleconsultations.slm_benchmark_specialty_prompt import (  # noqa: E402
    ENVELOPE_KIND,
    PROMPT_VERSION,
    PROMPT_VERSION_CHAT_JSON_V3,
    PROMPT_VERSION_CHAT_V2,
    PROMPT_VERSION_PLAIN_V1,
    build_chat_messages,
    build_prompt_v1_plain,
    call_llama_cpp_chat,
    coerce_specialty_field,
    extract_json_object,
    is_json_abstention_value,
    infer_chat_template_family,
    strip_specialty_output,
)
from teleconsultations.train_lora_hf import _extract_label  # noqa: E402

EXPERIMENT_ROOT = REPO / "teleconsultations" / "processed" / "experiments" / "slm_benchmark_specialty"
FIXED_SAMPLES_ROOT = EXPERIMENT_ROOT / "fixed_samples"
SMOKE_SAMPLES_ROOT = FIXED_SAMPLES_ROOT / "smoke"
DEFAULT_CONFIG = REPO / "teleconsultations" / "slm_benchmark_specialty_config.json"
SMOKE_DEFAULT_N = 5
SMOKE_DEFAULT_RUNS = 1

ABSTENTION_MARKERS = frozenset(
    {
        "sem sugestao",
        "sem sugestão",
        "sem sugestao.",
        "nenhuma",
        "nao sei",
        "não sei",
    }
)

@dataclass
class SpecialtyRunRow:
    case_id: str
    true_specialty: str
    model_id: str
    run_idx: int
    raw_content: str
    predicted_specialty: str
    valid_json: int
    has_required_field: int
    parse_success: int
    valid_specialty: int
    is_abstention: int
    is_hallucination: int
    semantic_coverage: int
    latency_ms: float
    is_timeout_or_error: int
    ram_mb_peak: float | None
    vram_mb_peak: float | None
    temperature: float
    top_p: float
    top_k: int
    n_predict: int
    phase: str
    prompt_version: str
    envelope_kind: str
    chat_template_family: str


def _norm_abstention(s: str) -> str:
    t = s.strip().lower()
    t = re.sub(r"\s+", " ", t)
    return t


def _is_abstention(label: str) -> bool:
    n = _norm_abstention(label)
    return n in ABSTENTION_MARKERS or n.startswith("sem sugest")


def _jaccard_labels(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    u = a | b
    return len(a & b) / len(u) if u else 1.0


def _empty_parse_result(*, valid_json: int = 0) -> dict[str, Any]:
    return {
        "predicted_specialty": "",
        "valid_json": valid_json,
        "has_required_field": 0,
        "parse_success": 0,
        "valid_specialty": 0,
        "is_abstention": 0,
        "is_hallucination": 0,
        "semantic_coverage": 0,
    }


def _json_abstention_result() -> dict[str, Any]:
    """Abstencao protocolar: {"specialty": ""} — nunca conta como alucinacao."""
    return {
        "predicted_specialty": "",
        "valid_specialty": 0,
        "is_abstention": 1,
        "is_hallucination": 0,
        "semantic_coverage": 0,
    }


def _finalize_label_prediction(raw_label: str, *, known_labels: set[str]) -> dict[str, Any]:
    if raw_label == "":
        return _json_abstention_result()
    pred = _extract_label(raw_label, known_labels)
    if not pred or _is_abstention(pred):
        return {
            "predicted_specialty": "Sem sugestao",
            "valid_specialty": 0,
            "is_abstention": 1,
            "is_hallucination": 0,
            "semantic_coverage": 0,
        }
    valid = int(pred in known_labels)
    halluc = int(not valid and not _is_abstention(pred))
    return {
        "predicted_specialty": pred,
        "valid_specialty": valid,
        "is_abstention": 0,
        "is_hallucination": halluc,
        "semantic_coverage": valid,
    }


def _parse_specialty_json_output(
    content: str,
    *,
    known_labels: set[str],
) -> dict[str, Any]:
    if content.startswith("REQUEST_") or not str(content).strip():
        return _empty_parse_result()

    ok_json, obj = extract_json_object(content)
    if not ok_json or obj is None:
        return _empty_parse_result()

    has_field = int("specialty" in obj)
    if not has_field:
        out = _empty_parse_result(valid_json=1)
        out["has_required_field"] = 0
        return out

    raw_val = obj.get("specialty")
    if is_json_abstention_value(raw_val):
        label_bits = _json_abstention_result()
    elif not isinstance(raw_val, str):
        label_bits = {
            "predicted_specialty": str(raw_val) if raw_val is not None else "",
            "valid_specialty": 0,
            "is_abstention": 0,
            "is_hallucination": 1,
            "semantic_coverage": 0,
        }
    else:
        label_bits = _finalize_label_prediction(raw_val.strip(), known_labels=known_labels)
    parse_ok = int(not content.startswith("REQUEST_") and has_field and ok_json)
    return {
        **label_bits,
        "valid_json": 1,
        "has_required_field": has_field,
        "parse_success": parse_ok,
    }


def _parse_specialty_plain_output(
    content: str,
    *,
    known_labels: set[str],
) -> dict[str, Any]:
    if content.startswith("REQUEST_") or not str(content).strip():
        return _empty_parse_result()
    cleaned = strip_specialty_output(content)
    label_bits = _finalize_label_prediction(cleaned, known_labels=known_labels)
    parse_ok = int(bool(str(content).strip()) and not content.startswith("REQUEST_"))
    return {
        **label_bits,
        "valid_json": 0,
        "has_required_field": int(label_bits["is_abstention"] or label_bits["valid_specialty"]),
        "parse_success": parse_ok,
    }


def _parse_specialty_output(
    content: str,
    *,
    known_labels: set[str],
    prompt_version: str,
) -> dict[str, Any]:
    if prompt_version == PROMPT_VERSION_CHAT_JSON_V3:
        return _parse_specialty_json_output(content, known_labels=known_labels)
    if prompt_version == PROMPT_VERSION_PLAIN_V1:
        # Prompt plano v1 atualizado tambem pede JSON; tentar JSON primeiro.
        json_try = _parse_specialty_json_output(content, known_labels=known_labels)
        if json_try["valid_json"]:
            return json_try
        return _parse_specialty_plain_output(content, known_labels=known_labels)
    # specialty_chat_v2: texto livre (legado)
    return _parse_specialty_plain_output(content, known_labels=known_labels)


def _resolve_prompt_settings(cfg: dict[str, Any], infer_cfg: dict[str, Any]) -> dict[str, Any]:
    prompt_cfg = cfg.get("prompt") or {}
    version = str(prompt_cfg.get("version") or infer_cfg.get("prompt_version") or PROMPT_VERSION)
    use_chat = bool(
        infer_cfg.get("use_chat_completions", infer_cfg.get("chat_multi_turn", True))
    )
    if version == PROMPT_VERSION_PLAIN_V1:
        use_chat = False
    if version == PROMPT_VERSION_CHAT_JSON_V3:
        use_chat = True
    return {
        "prompt_version": version,
        "envelope_kind": ENVELOPE_KIND if use_chat else "plain_completion",
        "use_chat": use_chat,
        "expects_json": version in {PROMPT_VERSION_CHAT_JSON_V3, PROMPT_VERSION_PLAIN_V1},
    }


def _load_cohort(cfg: dict[str, Any], cohort_csv: Path | None) -> pd.DataFrame:
    cohort_cfg = dict(cfg["cohort"])
    cohort_cfg.setdefault("split_unspecified_neurology", True)
    return load_v2_stable_cohort(csv_path=cohort_csv, cohort_cfg=cohort_cfg)


def _vocab_from_cohort(cohort: pd.DataFrame) -> list[str]:
    labels = sorted(cohort["specialty_label"].astype(str).unique().tolist())
    if len(labels) != 19:
        raise ValueError(f"Esperadas 19 especialidades na coorte; obtido {len(labels)}.")
    return labels


def _fixed_sample_paths(phase_key: str) -> tuple[Path, Path]:
    phase_dir = FIXED_SAMPLES_ROOT / phase_key
    return phase_dir, phase_dir / "vocabulario_19_especialidades.json"


def prepare_smoke_sample(
    cfg: dict[str, Any],
    cohort_csv: Path | None,
    *,
    n_cases: int = SMOKE_DEFAULT_N,
) -> None:
    """Painel minimo estratificado para validar pipeline (default 5 casos)."""
    cohort = _load_cohort(cfg, cohort_csv)
    _vocab_from_cohort(cohort)
    sample = stratified_sample(
        cohort,
        n_cases=n_cases,
        label_col="specialty_label",
        random_state=int(cfg["phases"]["phase1_screening"]["sampling"]["random_state"]),
        sample_tag="benchmark_specialty_smoke",
    )
    SMOKE_SAMPLES_ROOT.mkdir(parents=True, exist_ok=True)
    export = build_sample_export(sample, "benchmark_specialty_smoke")
    export.to_csv(SMOKE_SAMPLES_ROOT / "sample_5_specialty.csv", index=False, encoding="utf-8")
    dist = specialty_distribution_table(sample, cohort, "specialty_label")
    dist.to_csv(SMOKE_SAMPLES_ROOT / "sample_specialty_distribution.csv", index=False, encoding="utf-8")
    print(f"[ok] smoke: {SMOKE_SAMPLES_ROOT / 'sample_5_specialty.csv'} ({n_cases} casos)")


def prepare_fixed_samples(cfg: dict[str, Any], cohort_csv: Path | None) -> None:
    """Gera amostras estratificadas fixas para ambas as fases (reproducibilidade)."""
    cohort = _load_cohort(cfg, cohort_csv)
    vocab = _vocab_from_cohort(cohort)
    vocab_path = FIXED_SAMPLES_ROOT / "vocabulario_19_especialidades.json"
    vocab_path.parent.mkdir(parents=True, exist_ok=True)
    vocab_path.write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")

    for phase_key, phase_cfg in cfg["phases"].items():
        sampling = phase_cfg["sampling"]
        phase_dir = FIXED_SAMPLES_ROOT / phase_key
        phase_dir.mkdir(parents=True, exist_ok=True)
        n_cases = int(sampling["n_cases"])
        sample = stratified_sample(
            cohort,
            n_cases=n_cases,
            label_col=sampling["stratify_column"],
            random_state=int(sampling["random_state"]),
            sample_tag=sampling["sample_tag"],
        )
        export = build_sample_export(sample, sampling["sample_tag"])
        sample_path = phase_dir / sampling["sample_filename"]
        export.to_csv(sample_path, index=False, encoding="utf-8")
        dist = specialty_distribution_table(sample, cohort, sampling["stratify_column"])
        dist_path = phase_dir / sampling["distribution_filename"]
        dist.to_csv(dist_path, index=False, encoding="utf-8")
        print(f"[ok] {phase_key}: {sample_path} ({n_cases} casos, {len(vocab)} classes)")


def _load_sample_for_phase(phase_key: str, phase_cfg: dict[str, Any]) -> pd.DataFrame:
    sampling = phase_cfg["sampling"]
    sample_path = FIXED_SAMPLES_ROOT / phase_key / sampling["sample_filename"]
    if not sample_path.is_file():
        raise FileNotFoundError(
            f"Amostra fixa ausente: {sample_path}. "
            "Execute --prepare-only ou scripts/plan_specialty_benchmark_samples.py"
        )
    export = pd.read_csv(sample_path)
    return pd.DataFrame(
        {
            "case_id": export["case_id"].astype(str),
            "specialty_label": export["especialidade"].astype(str),
            "primary_text": export["primary_text"].astype(str),
        }
    )


def run_model_benchmark(
    *,
    sample: pd.DataFrame,
    model_cfg: dict[str, Any],
    infer_cfg: dict[str, Any],
    prompt_settings: dict[str, Any],
    known_labels: set[str],
    specialty_list: list[str],
    phase: str,
    out_model_dir: Path,
    save_raw: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    model_id = str(model_cfg["id"])
    url = str(model_cfg["url"])
    chat_family = str(
        model_cfg.get("chat_template_family") or infer_chat_template_family(model_id)
    )
    runs_per_case = int(infer_cfg["runs_per_case"])
    temperature = float(infer_cfg["temperature"])
    top_p = float(infer_cfg["top_p"])
    top_k = int(infer_cfg["top_k"])
    n_predict = int(infer_cfg["n_predict"])
    timeout_s = int(infer_cfg["request_timeout_s"])
    force_json = bool(infer_cfg.get("force_json_object", False))
    use_chat = bool(prompt_settings["use_chat"])
    prompt_version = str(prompt_settings["prompt_version"])
    envelope_kind = str(prompt_settings["envelope_kind"])

    rows: list[SpecialtyRunRow] = []
    raw_dir = out_model_dir / "raw_outputs"
    if save_raw:
        raw_dir.mkdir(parents=True, exist_ok=True)

    for _, r in sample.iterrows():
        case_id = str(r["case_id"])
        true_spec = str(r["specialty_label"])
        primary_text = str(r["primary_text"])
        messages = build_chat_messages(
            primary_text=primary_text,
            specialty_list=specialty_list,
            prompt_version=prompt_version,
        )
        prompt_plain = build_prompt_v1_plain(primary_text, specialty_list)
        use_force_json = force_json or bool(prompt_settings.get("expects_json"))

        for run_idx in range(runs_per_case):
            ram_before = _process_ram_mb()
            vram_before = _gpu_mem_used_mb()
            if use_chat:
                content, latency_ms, timed_out = call_llama_cpp_chat(
                    completion_url=url,
                    messages=messages,
                    timeout_s=timeout_s,
                    max_tokens=n_predict,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    force_json_object=use_force_json,
                )
            else:
                content, latency_ms, timed_out = _call_llama_cpp(
                    url=url,
                    prompt=prompt_plain,
                    timeout_s=timeout_s,
                    n_predict=n_predict,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    force_json_object=force_json,
                )
            ram_after = _process_ram_mb()
            vram_after = _gpu_mem_used_mb()
            parsed = _parse_specialty_output(
                content, known_labels=known_labels, prompt_version=prompt_version
            )
            is_err = int(timed_out or str(content).startswith("REQUEST_"))

            rows.append(
                SpecialtyRunRow(
                    case_id=case_id,
                    true_specialty=true_spec,
                    model_id=model_id,
                    run_idx=run_idx,
                    raw_content=content,
                    predicted_specialty=parsed["predicted_specialty"],
                    valid_json=parsed["valid_json"],
                    has_required_field=parsed["has_required_field"],
                    parse_success=parsed["parse_success"],
                    valid_specialty=parsed["valid_specialty"],
                    is_abstention=parsed["is_abstention"],
                    is_hallucination=parsed["is_hallucination"],
                    semantic_coverage=parsed["semantic_coverage"],
                    latency_ms=latency_ms,
                    is_timeout_or_error=is_err,
                    ram_mb_peak=max(x for x in [ram_before, ram_after] if x is not None)
                    if any(x is not None for x in [ram_before, ram_after])
                    else None,
                    vram_mb_peak=max(x for x in [vram_before, vram_after] if x is not None)
                    if any(x is not None for x in [vram_before, vram_after])
                    else None,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    n_predict=n_predict,
                    phase=phase,
                    prompt_version=prompt_version,
                    envelope_kind=envelope_kind,
                    chat_template_family=chat_family,
                )
            )
            if save_raw:
                raw_path = raw_dir / f"{case_id}_run{run_idx}.json"
                raw_path.write_text(
                    json.dumps(
                        {
                            "prompt_version": prompt_version,
                            "envelope_kind": envelope_kind,
                            "chat_template_family": chat_family,
                            "messages": messages if use_chat else None,
                            "prompt_plain": prompt_plain if not use_chat else None,
                            "response": content,
                            "parsed": parsed,
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )

    runs_df = pd.DataFrame([asdict(x) for x in rows])
    cons_rows = []
    for case_id, grp in runs_df.groupby("case_id"):
        sets = [{str(x)} for x in grp["predicted_specialty"].tolist()]
        if len(sets) <= 1:
            jac = 1.0
        else:
            pairs = list(itertools.combinations(sets, 2))
            jac = float(sum(_jaccard_labels(a, b) for a, b in pairs) / len(pairs))
        exact = int(len(sets) >= 1 and all(s == sets[0] for s in sets))
        cons_rows.append(
            {
                "model_id": model_id,
                "case_id": case_id,
                "true_specialty": grp["true_specialty"].iloc[0],
                "consistency_jaccard": jac,
                "exact_consensus_rate": exact,
            }
        )
    return runs_df, pd.DataFrame(cons_rows)


def aggregate_model_summary(
    runs_df: pd.DataFrame,
    cons_df: pd.DataFrame,
    model_cfg: dict[str, Any],
    infer_cfg: dict[str, Any],
    n_cases: int,
    phase: str,
) -> dict[str, Any]:
    lat = runs_df.loc[runs_df["is_timeout_or_error"] == 0, "latency_ms"]
    parse_ok = runs_df["parse_success"].astype(int) == 1
    valid_json = runs_df["valid_json"].astype(int) == 1
    summary = {
        "phase": phase,
        "model_id": model_cfg["id"],
        "display_name": model_cfg.get("display_name", model_cfg["id"]),
        "gguf_file": model_cfg.get("gguf_file"),
        "n_cases": n_cases,
        "n_records": int(len(runs_df)),
        "expected_records": n_cases * int(infer_cfg["runs_per_case"]),
        "temperature": infer_cfg["temperature"],
        "top_p": infer_cfg["top_p"],
        "runs_per_case": infer_cfg["runs_per_case"],
        "valid_json_rate": float(valid_json.mean()),
        "parse_success_rate": float(parse_ok.mean()),
        "valid_specialty_rate": float(runs_df["valid_specialty"].mean()),
        "abstention_rate": float(runs_df["is_abstention"].mean()),
        "hallucination_rate": float(runs_df["is_hallucination"].mean()),
        "semantic_coverage_rate": float(runs_df["semantic_coverage"].mean()),
        "failure_timeout_rate": float(runs_df["is_timeout_or_error"].mean()),
        "latency_ms_mean": float(lat.mean()) if len(lat) else None,
        "latency_ms_p50": float(lat.quantile(0.5)) if len(lat) else None,
        "latency_ms_p95": float(lat.quantile(0.95)) if len(lat) else None,
        "ram_mb_peak_mean": float(runs_df["ram_mb_peak"].dropna().mean())
        if runs_df["ram_mb_peak"].notna().any()
        else None,
        "vram_mb_peak_mean": float(runs_df["vram_mb_peak"].dropna().mean())
        if runs_df["vram_mb_peak"].notna().any()
        else None,
        "vram_mb_peak_max": float(runs_df["vram_mb_peak"].dropna().max())
        if runs_df["vram_mb_peak"].notna().any()
        else None,
        "consistency_jaccard_mean": float(cons_df["consistency_jaccard"].mean()),
        "exact_consensus_rate_mean": float(cons_df["exact_consensus_rate"].mean()),
        "exact_consensus_count": int(cons_df["exact_consensus_rate"].sum()),
    }
    summary.update(_supervised_metrics(runs_df))
    return summary


def _supervised_metrics(runs_df: pd.DataFrame) -> dict[str, Any]:
    """Moda por caso (phase2) vs rotulo humano."""
    from sklearn.metrics import accuracy_score, f1_score

    mode_rows = []
    for case_id, grp in runs_df.groupby("case_id"):
        preds = grp["predicted_specialty"].astype(str).tolist()
        mode = pd.Series(preds).mode()
        pred = str(mode.iloc[0]) if len(mode) else "Sem sugestao"
        mode_rows.append(
            {
                "case_id": case_id,
                "true_specialty": grp["true_specialty"].iloc[0],
                "pred_mode": pred,
            }
        )
    panel = pd.DataFrame(mode_rows)
    y_true = panel["true_specialty"].astype(str)
    y_pred = panel["pred_mode"].astype(str)
    labels = sorted(set(y_true) | set(y_pred))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "n_eval_cases": int(len(panel)),
    }


def write_latex_table(summary_df: pd.DataFrame, path: Path, phase: str) -> None:
    if phase == "phase2_deep_dive":
        cols = [
            ("Modelo", "display_name"),
            ("Acuracia", "accuracy"),
            ("Macro-F1", "macro_f1"),
            ("Weighted-F1", "weighted_f1"),
            ("Abstencao", "abstention_rate"),
            ("Jaccard", "consistency_jaccard_mean"),
        ]
        caption = "Benchmark SLM especialidade — fase 2 (50 casos, 10 runs, T=0.7)."
    else:
        cols = [
            ("Modelo", "display_name"),
            ("JSON valido", "valid_json_rate"),
            ("Rotulo valido", "valid_specialty_rate"),
            ("Acuracia", "accuracy"),
            ("Macro-F1", "macro_f1"),
            ("Abstencao", "abstention_rate"),
            ("Alucinacao", "hallucination_rate"),
            ("Jaccard", "consistency_jaccard_mean"),
            ("Consenso exato", "exact_consensus_count"),
            ("p50 (ms)", "latency_ms_p50"),
        ]
        caption = "Benchmark SLM especialidade — fase 1 (120 casos, 5 runs, T=0.2)."
    lines = [
        f"% Gerado automaticamente — {phase}",
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{tab:slm-benchmark-specialty-{phase.replace('_', '-')}",
        "\\footnotesize",
        "\\begin{tabular}{l" + "r" * (len(cols) - 1) + "}",
        "\\toprule",
        " & ".join(c[0] for c in cols) + " \\\\",
        "\\midrule",
    ]
    for _, row in summary_df.iterrows():
        vals = []
        for _, key in cols:
            v = row.get(key)
            if isinstance(v, float):
                vals.append(f"{v:.3f}")
            else:
                vals.append(str(v) if v is not None else "---")
        lines.append(" & ".join(vals) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_text_summary(
    summary_df: pd.DataFrame,
    meta: dict[str, Any],
    path: Path,
) -> None:
    phase = meta["phase"]
    lines = [
        f"# Resumo — Benchmark SLM especialidade ({phase})",
        "",
        f"- Run ID: `{meta['run_id']}`",
        f"- Amostra: {meta['n_sample']} casos estratificados (19 especialidades)",
        f"- Inferencia: T={meta['inference']['temperature']}, runs/caso={meta['inference']['runs_per_case']}",
        "",
        "```",
        summary_df.to_string(index=False),
        "```",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--phase",
        choices=["phase1_screening", "phase2_deep_dive"],
        default=None,
        help="Obrigatorio exceto com --prepare-only",
    )
    parser.add_argument("--cohort-csv", type=Path, default=None)
    parser.add_argument("--prepare-only", action="store_true", help="Gera fixed_samples/ para ambas as fases")
    parser.add_argument("--prepare-smoke", action="store_true", help="Gera fixed_samples/smoke/ (5 casos)")
    parser.add_argument("--prepare-fixed-all", action="store_true", help="Alias: regenera todas as amostras fixas")
    parser.add_argument("--smoke", action="store_true", help="Usa amostra smoke (5 casos, 1 run/caso)")
    parser.add_argument("--smoke-n", type=int, default=SMOKE_DEFAULT_N, help="Casos no smoke (se regenerar)")
    parser.add_argument("--models", type=str, default="", help="IDs separados por virgula")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--save-raw", action="store_true")
    parser.add_argument("--skip-optional", action="store_true")
    parser.add_argument(
        "--prompt-version",
        choices=[
            PROMPT_VERSION_CHAT_JSON_V3,
            PROMPT_VERSION_CHAT_V2,
            PROMPT_VERSION_PLAIN_V1,
        ],
        default=None,
        help="Sobrescreve cfg.prompt.version (v3 = JSON; v2 = texto livre legado)",
    )
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))

    if args.prepare_smoke:
        prepare_smoke_sample(cfg, args.cohort_csv, n_cases=args.smoke_n)
        if not args.prepare_only and not args.prepare_fixed_all:
            return

    if args.prepare_only or args.prepare_fixed_all:
        prepare_fixed_samples(cfg, args.cohort_csv)
        prepare_smoke_sample(cfg, args.cohort_csv, n_cases=args.smoke_n)
        return

    if not args.phase:
        parser.error("--phase e obrigatorio para executar inferencia")
    phase_key = args.phase
    phase_cfg = cfg["phases"][phase_key]
    infer_cfg = dict(phase_cfg["inference"])
    sampling = dict(phase_cfg["sampling"])
    if args.prompt_version:
        cfg = dict(cfg)
        cfg["prompt"] = dict(cfg.get("prompt") or {})
        cfg["prompt"]["version"] = args.prompt_version
    prompt_settings = _resolve_prompt_settings(cfg, infer_cfg)

    cohort = _load_cohort(cfg, args.cohort_csv)
    vocab = _vocab_from_cohort(cohort)
    known_labels = set(vocab)

    smoke_run = bool(args.smoke)
    if smoke_run:
        smoke_csv = SMOKE_SAMPLES_ROOT / "sample_5_specialty.csv"
        if not smoke_csv.is_file():
            prepare_smoke_sample(cfg, args.cohort_csv, n_cases=args.smoke_n)
        export = pd.read_csv(smoke_csv)
        sample = pd.DataFrame(
            {
                "case_id": export["case_id"].astype(str),
                "specialty_label": export["especialidade"].astype(str),
                "primary_text": export["primary_text"].astype(str),
            }
        )
        infer_cfg["runs_per_case"] = SMOKE_DEFAULT_RUNS
        sampling["n_cases"] = len(sample)
    else:
        sample = _load_sample_for_phase(phase_key, phase_cfg)

    if args.output_dir:
        out_root = Path(args.output_dir)
        run_id = out_root.name
    else:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        prefix = "smoke_" if smoke_run else ""
        out_root = EXPERIMENT_ROOT / "runs" / phase_key / f"{prefix}{run_id}"
    out_root.mkdir(parents=True, exist_ok=True)

    # Copiar amostra e vocabulario para o run (rastreabilidade)
    run_samples = out_root / "samples"
    run_samples.mkdir(exist_ok=True)
    if smoke_run:
        pd.read_csv(SMOKE_SAMPLES_ROOT / "sample_5_specialty.csv").to_csv(
            run_samples / "sample_5_specialty.csv", index=False
        )
    else:
        fixed_sample = FIXED_SAMPLES_ROOT / phase_key / sampling["sample_filename"]
        pd.read_csv(fixed_sample).to_csv(run_samples / sampling["sample_filename"], index=False)
    vocab_src = FIXED_SAMPLES_ROOT / "vocabulario_19_especialidades.json"
    if vocab_src.is_file():
        (run_samples / "vocabulario_19_especialidades.json").write_text(
            vocab_src.read_text(encoding="utf-8"), encoding="utf-8"
        )

    model_filter = [m.strip() for m in args.models.split(",") if m.strip()]
    models = cfg["models"]
    if model_filter:
        models = [m for m in models if m["id"] in model_filter]
    elif phase_key == "phase2_deep_dive":
        ids = phase_cfg.get("model_ids") or [
            m["id"] for m in cfg["models"] if m.get("phase2_candidate")
        ]
        models = [m for m in models if m["id"] in ids]
    else:
        models = [m for m in models if m.get("phase1", True)]
    if args.skip_optional:
        models = [m for m in models if not m.get("optional")]

    summaries: list[dict[str, Any]] = []
    for model_cfg in models:
        model_id = model_cfg["id"]
        print(f"[run] {phase_key} — {model_id}")
        out_model = out_root / "by_model" / model_id
        out_model.mkdir(parents=True, exist_ok=True)
        runs_df, cons_df = run_model_benchmark(
            sample=sample,
            model_cfg=model_cfg,
            infer_cfg=infer_cfg,
            prompt_settings=prompt_settings,
            known_labels=known_labels,
            specialty_list=vocab,
            phase=phase_key,
            out_model_dir=out_model,
            save_raw=args.save_raw,
        )
        runs_df.to_csv(out_model / "runs_detailed.csv", index=False, encoding="utf-8")
        cons_df.to_csv(out_model / "consistency_by_case.csv", index=False, encoding="utf-8")

        summary = aggregate_model_summary(
            runs_df, cons_df, model_cfg, infer_cfg, len(sample), phase_key
        )
        if phase_key == "phase2_deep_dive":
            # Matriz de confusao (moda por caso)
            from sklearn.metrics import confusion_matrix

            mode_rows = []
            for case_id, grp in runs_df.groupby("case_id"):
                preds = grp["predicted_specialty"].astype(str).tolist()
                mode = pd.Series(preds).mode()
                pred = str(mode.iloc[0]) if len(mode) else "Sem sugestao"
                mode_rows.append((grp["true_specialty"].iloc[0], pred))
            y_t = [a for a, _ in mode_rows]
            y_p = [b for _, b in mode_rows]
            labels = sorted(set(y_t) | set(y_p))
            cm = confusion_matrix(y_t, y_p, labels=labels)
            cm_df = pd.DataFrame(cm, index=labels, columns=labels)
            cm_df.index.name = "true_label"
            cm_df.to_csv(out_model / "confusion_matrix.csv", encoding="utf-8")
        summaries.append(summary)

    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(out_root / "aggregate_summary.csv", index=False, encoding="utf-8")
    write_latex_table(summary_df, out_root / "tabela_resumo_benchmark.tex", phase_key)

    meta = {
        "run_id": run_id,
        "phase": phase_key,
        "smoke": smoke_run,
        "task": cfg["task"],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "prompt": {
            "version": prompt_settings["prompt_version"],
            "envelope_kind": prompt_settings["envelope_kind"],
            "note": (
                "Conteudo unico (system+user); envelope = chat template nativo do GGUF "
                "via /v1/chat/completions no llama.cpp."
            ),
        },
        "cohort": cfg["cohort"],
        "sampling": sampling,
        "inference": infer_cfg,
        "hardware_reference": cfg.get("hardware_reference"),
        "models_run": [m["id"] for m in models],
        "n_cohort_eligible": int(len(cohort)),
        "n_sample": int(len(sample)),
        "specialty_vocab": vocab,
    }
    (out_root / "benchmark_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_text_summary(summary_df, meta, out_root / "RESUMO_BENCHMARK.md")
    print(f"[ok] Resultados em {out_root}")


if __name__ == "__main__":
    main()

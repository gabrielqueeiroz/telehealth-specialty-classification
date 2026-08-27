"""
Benchmark SLM v2-stable: extracao estruturada CIAP-2 a partir de primary_text.

Gera amostra estratificada (120 casos), executa inferencias via llama.cpp /completion,
agrega metricas, figuras, tabela LaTeX e resumo textual.

Uso:
  # Apenas preparar amostra + metadados (sem chamar SLM):
  python scripts/run_slm_benchmark_v2_stable.py --prepare-only

  # Rodada completa (requer servidores llama.cpp ativos):
  python scripts/run_slm_benchmark_v2_stable.py

  # Subconjunto de modelos:
  python scripts/run_slm_benchmark_v2_stable.py --models qwen2.5_3b_q4,tinyllama_1.1b_q4
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from teleconsultations.dataset import build_classification_table, load_internal
from teleconsultations.ontologies.ciap2 import load_ciap2_index

PROMPT_TEMPLATE = """Voce e um assistente de triagem medica.
Extraia codigos CIAP-2 relevantes do relato abaixo.
Retorne APENAS JSON valido com o formato:
{{"ciap_codes": ["A03", "N01"], "notes": "texto curto opcional"}}

Regras:
- Use apenas codigos CIAP-2 validos.
- Formato de codigo CIAP-2: UMA letra (A-Z) + DOIS digitos (ex.: A03, N01, K86).
- Nao use codigos CID-10 (ex.: I20, E11.64) nem codigos com ponto.
- Nao invente codigos.
- Se nao houver evidencia suficiente, retorne {{"ciap_codes": []}}.

Relato:
{case_text}
"""

CIAP_RE = re.compile(r"^[A-Z]\d{2}$")
CID10_RE = re.compile(r"^[A-Z]\d{2}(\.\d+)?$")


@dataclass
class RunRow:
    case_id: str
    specialty_label: str
    model_id: str
    run_idx: int
    prompt: str
    raw_content: str
    valid_json: int
    has_required_field: int
    raw_ciap_codes: list[str]
    ciap_codes: list[str]
    n_codes_raw: int
    n_codes_valid_ciap: int
    n_hallucinated_any: int
    n_cid10_like: int
    n_invalid_format: int
    n_not_in_ontology: int
    latency_ms: float
    is_timeout_or_error: int
    ram_mb_peak: float | None
    vram_mb_peak: float | None
    temperature: float
    top_p: float
    top_k: int
    n_predict: int
    strict_ciap_filter: int


def _normalize_code(code: str) -> str:
    return str(code).strip().upper()


def _extract_json_substring(raw: str) -> str | None:
    s = raw.strip()
    if not s:
        return None
    if s.startswith("{") and s.endswith("}"):
        return s
    start = s.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start : i + 1]
    return None


def _safe_parse_output(content: str) -> tuple[bool, dict[str, Any] | None]:
    chunk = _extract_json_substring(content)
    if not chunk:
        return False, None
    try:
        obj = json.loads(chunk)
    except json.JSONDecodeError:
        return False, None
    if not isinstance(obj, dict):
        return False, None
    return True, obj


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    u = a | b
    return len(a & b) / len(u) if u else 1.0


def _classify_code(code: str, ciap_set: set[str]) -> tuple[bool, bool, bool]:
    """Returns (is_cid10_like, invalid_format, not_in_ontology)."""
    c = _normalize_code(code)
    if not c:
        return False, True, False
    if "." in c or CID10_RE.match(c) and not CIAP_RE.match(c):
        return True, False, False
    if not CIAP_RE.match(c):
        return False, True, False
    if c not in ciap_set:
        return False, False, True
    return False, False, False


def _gpu_mem_used_mb() -> float | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
        return float(out.strip().splitlines()[0].strip())
    except Exception:
        return None


def _process_ram_mb() -> float | None:
    try:
        import psutil

        return float(psutil.Process().memory_info().rss) / (1024 * 1024)
    except Exception:
        return None


def _prepare_raw_internal(df: pd.DataFrame) -> pd.DataFrame:
    """Colunas derivadas esperadas por build_classification_table (snapshot bruto)."""
    import ast

    out = df.copy()

    def _first_specialty(value) -> str | None:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return None
        raw = str(value).strip()
        if not raw:
            return None
        try:
            parsed = ast.literal_eval(raw)
            if isinstance(parsed, list) and parsed:
                return str(parsed[0]).strip() or None
            return str(parsed).strip() or None
        except Exception:
            return raw.split(";")[0].strip() or None

    def _normalize_status(v) -> str:
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return "unknown"
        s = str(v).strip().lower()
        if s in {"done", "closed", "finished", "finalizado", "concluido", "concluída"}:
            return "completed"
        if s in {"open", "pending", "in_progress", "novo"}:
            return "pending"
        return s or "unknown"

    if "teleconsultation_id" not in out.columns and "doc_id" in out.columns:
        out["teleconsultation_id"] = out["doc_id"].astype(str)
    if "registration_datetime" not in out.columns and "registrationdate" in out.columns:
        out["registration_datetime"] = pd.to_datetime(
            out["registrationdate"], errors="coerce", utc=True, dayfirst=True
        ).astype("string")
    if "status_normalized" not in out.columns and "status" in out.columns:
        out["status_normalized"] = out["status"].map(_normalize_status)
    if "medicalspecialty_first" not in out.columns and "medicalspecialty" in out.columns:
        out["medicalspecialty_first"] = out["medicalspecialty"].map(_first_specialty)
    return out


def load_v2_stable_cohort(
    *,
    csv_path: Path | None,
    cohort_cfg: dict[str, Any],
) -> pd.DataFrame:
    path = csv_path or (REPO / "data" / "internal" / "teleconsultations_internal.csv")
    if not path.is_file():
        alt = REPO / "teleconsultations" / "internal" / "teleconsultations_internal.csv"
        path = alt if alt.is_file() else path
    raw = _prepare_raw_internal(load_internal(path, prefer_parquet=False))
    start = cohort_cfg.get("registration_start", "2025-01-01")
    if "registration_datetime" in raw.columns:
        ts = pd.to_datetime(raw["registration_datetime"], errors="coerce", utc=True)
        raw = raw.loc[ts >= pd.Timestamp(start, tz="UTC")].copy()
    table = build_classification_table(
        raw,
        target_mode=cohort_cfg.get("target_mode", "single"),
        status=cohort_cfg.get("status", "completed"),
        min_label_count=int(cohort_cfg.get("min_label_count", 5)),
        with_code_dict=False,
        include_cid10=False,
        normalize_specialties=True,
        split_unspecified_neurology=True,
    )
    table = table.rename(columns={"teleconsultation_id": "case_id"})
    return table


def _allocate_proportional(counts: pd.Series, n_slots: int) -> pd.Series:
    """Distribui n_slots entre classes com metodo do maior resto (soma exata)."""
    if n_slots <= 0:
        return pd.Series(0, index=counts.index, dtype=int)
    total = float(counts.sum())
    exact = counts / total * n_slots
    alloc = np.floor(exact).astype(int)
    remainder = int(n_slots - int(alloc.sum()))
    if remainder > 0:
        for lab in (exact - alloc).nlargest(remainder).index:
            alloc[lab] += 1
    return alloc.astype(int)


def stratified_sample(
    df: pd.DataFrame,
    *,
    n_cases: int,
    label_col: str,
    random_state: int,
    sample_tag: str,
) -> pd.DataFrame:
    if n_cases > len(df):
        raise ValueError(f"n_cases={n_cases} > coorte elegivel={len(df)}")
    rng = np.random.default_rng(random_state)
    counts = df[label_col].value_counts()
    n_classes = len(counts)
    if n_cases >= n_classes:
        alloc = pd.Series(1, index=counts.index, dtype=int)
        alloc = alloc + _allocate_proportional(counts, n_cases - n_classes)
    else:
        alloc = _allocate_proportional(counts, n_cases)

    min_per_class = 1 if n_cases >= n_classes else 0
    while int(alloc.sum()) > n_cases:
        reducible = alloc[alloc > min_per_class]
        if reducible.empty:
            break
        alloc[reducible.idxmax()] -= 1
    while int(alloc.sum()) < n_cases:
        alloc[alloc.idxmax()] += 1

    parts: list[pd.DataFrame] = []
    for lab, k in alloc.items():
        if k <= 0:
            continue
        sub = df[df[label_col] == lab]
        k = min(int(k), len(sub))
        idx = rng.choice(len(sub), size=k, replace=False)
        part = sub.iloc[idx].copy()
        part["sample_tag"] = sample_tag
        part["stratum_specialty"] = lab
        parts.append(part)

    sample = pd.concat(parts, ignore_index=True)
    if len(sample) != n_cases:
        # fallback: completar ou truncar de forma reproduzivel
        if len(sample) < n_cases:
            remaining = df[~df["case_id"].isin(sample["case_id"])]
            extra = remaining.sample(n=n_cases - len(sample), random_state=random_state)
            extra["sample_tag"] = sample_tag
            extra["stratum_specialty"] = extra[label_col]
            sample = pd.concat([sample, extra], ignore_index=True)
        else:
            sample = sample.sample(n=n_cases, random_state=random_state).reset_index(drop=True)
    order = rng.permutation(len(sample))
    sample = sample.iloc[order].reset_index(drop=True)
    if n_cases >= len(counts):
        represented = set(sample[label_col].astype(str))
        missing = [str(lab) for lab in counts.index if counts[lab] > 0 and str(lab) not in represented]
        if missing:
            raise ValueError(
                f"Estratificacao incompleta (n_cases={n_cases}): "
                f"especialidades ausentes na amostra: {missing}"
            )
    return sample


def build_sample_export(sample: pd.DataFrame, sample_tag: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "case_id": sample["case_id"].astype(str),
            "especialidade": sample["specialty_label"].astype(str),
            "primary_text": sample["primary_text"].astype(str),
            "split": "benchmark_holdout",
            "amostra": sample_tag,
            "stratum_specialty": sample.get("stratum_specialty", sample["specialty_label"]).astype(str),
        }
    )


def specialty_distribution_table(sample: pd.DataFrame, cohort: pd.DataFrame, label_col: str) -> pd.DataFrame:
    n_sample = len(sample)
    n_cohort = len(cohort)
    vocab = sorted(cohort[label_col].astype(str).unique().tolist())
    rows = []
    for lab in vocab:
        n_s = int((sample[label_col].astype(str) == lab).sum())
        n_c = int((cohort[label_col].astype(str) == lab).sum())
        rows.append(
            {
                "especialidade": lab,
                "n_amostra": n_s,
                "pct_amostra": round(n_s / n_sample, 4) if n_sample else 0.0,
                "n_coorte_v2_stable": n_c,
                "pct_coorte_v2_stable": round(n_c / n_cohort, 4) if n_cohort else 0.0,
            }
        )
    return pd.DataFrame(rows).sort_values(["n_amostra", "especialidade"], ascending=[False, True])


def _call_llama_cpp(
    *,
    url: str,
    prompt: str,
    timeout_s: int,
    n_predict: int,
    temperature: float,
    top_p: float,
    top_k: int,
    force_json_object: bool,
) -> tuple[str, float, bool]:
    payload: dict[str, Any] = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "stream": False,
    }
    if force_json_object:
        payload["response_format"] = {"type": "json_object"}
    t0 = time.perf_counter()
    timed_out = False
    try:
        resp = requests.post(url, json=payload, timeout=timeout_s)
        resp.raise_for_status()
        content = str(resp.json().get("content", ""))
    except requests.Timeout:
        timed_out = True
        content = "REQUEST_TIMEOUT"
    except requests.RequestException as exc:
        content = f"REQUEST_ERROR: {exc}"
    elapsed = (time.perf_counter() - t0) * 1000.0
    return content, elapsed, timed_out


def _parse_inference(
    content: str,
    *,
    ciap_set: set[str],
    strict_ciap: bool,
) -> dict[str, Any]:
    ok, parsed = _safe_parse_output(content)
    raw_codes: list[str] = []
    ciap_codes: list[str] = []
    has_req = 0
    n_cid10 = n_inv = n_ont = 0
    if ok and parsed and isinstance(parsed.get("ciap_codes"), list):
        has_req = 1
        raw_codes = sorted({_normalize_code(x) for x in parsed["ciap_codes"] if str(x).strip()})
        for c in raw_codes:
            cid, inv, ont = _classify_code(c, ciap_set)
            n_cid10 += int(cid)
            n_inv += int(inv)
            n_ont += int(ont)
        if strict_ciap:
            ciap_codes = [c for c in raw_codes if c in ciap_set and CIAP_RE.match(c)]
        else:
            ciap_codes = raw_codes
    n_valid = sum(1 for c in raw_codes if c in ciap_set and CIAP_RE.match(c))
    return {
        "valid_json": int(ok),
        "has_required_field": has_req,
        "raw_ciap_codes": raw_codes,
        "ciap_codes": ciap_codes,
        "n_codes_raw": len(raw_codes),
        "n_codes_valid_ciap": n_valid,
        "n_hallucinated_any": int(n_cid10 + n_inv + n_ont > 0),
        "n_cid10_like": n_cid10,
        "n_invalid_format": n_inv,
        "n_not_in_ontology": n_ont,
    }


def run_model_benchmark(
    *,
    sample: pd.DataFrame,
    model_cfg: dict[str, Any],
    infer_cfg: dict[str, Any],
    ciap_set: set[str],
    out_model_dir: Path,
    save_raw: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    model_id = str(model_cfg["id"])
    url = str(model_cfg["url"])
    runs_per_case = int(infer_cfg["runs_per_case"])
    temperature = float(infer_cfg["temperature"])
    top_p = float(infer_cfg["top_p"])
    top_k = int(infer_cfg["top_k"])
    n_predict = int(infer_cfg["n_predict"])
    timeout_s = int(infer_cfg["request_timeout_s"])
    force_json = bool(infer_cfg["force_json_object"])
    strict_ciap = bool(infer_cfg["strict_ciap_filter"])

    rows: list[RunRow] = []
    raw_dir = out_model_dir / "raw_outputs"
    if save_raw:
        raw_dir.mkdir(parents=True, exist_ok=True)

    for _, r in sample.iterrows():
        case_id = str(r["case_id"])
        specialty = str(r["specialty_label"])
        case_text = str(r["primary_text"])
        prompt = PROMPT_TEMPLATE.format(case_text=case_text)

        for run_idx in range(runs_per_case):
            ram_before = _process_ram_mb()
            vram_before = _gpu_mem_used_mb()
            content, latency_ms, timed_out = _call_llama_cpp(
                url=url,
                prompt=prompt,
                timeout_s=timeout_s,
                n_predict=n_predict,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                force_json_object=force_json,
            )
            ram_after = _process_ram_mb()
            vram_after = _gpu_mem_used_mb()
            parsed = _parse_inference(content, ciap_set=ciap_set, strict_ciap=strict_ciap)
            is_err = int(timed_out or content.startswith("REQUEST_"))

            row = RunRow(
                case_id=case_id,
                specialty_label=specialty,
                model_id=model_id,
                run_idx=run_idx,
                prompt=prompt,
                raw_content=content,
                valid_json=parsed["valid_json"],
                has_required_field=parsed["has_required_field"],
                raw_ciap_codes=parsed["raw_ciap_codes"],
                ciap_codes=parsed["ciap_codes"],
                n_codes_raw=parsed["n_codes_raw"],
                n_codes_valid_ciap=parsed["n_codes_valid_ciap"],
                n_hallucinated_any=parsed["n_hallucinated_any"],
                n_cid10_like=parsed["n_cid10_like"],
                n_invalid_format=parsed["n_invalid_format"],
                n_not_in_ontology=parsed["n_not_in_ontology"],
                latency_ms=latency_ms,
                is_timeout_or_error=is_err,
                ram_mb_peak=max(x for x in [ram_before, ram_after] if x is not None) if any(
                    x is not None for x in [ram_before, ram_after]
                )
                else None,
                vram_mb_peak=max(x for x in [vram_before, vram_after] if x is not None) if any(
                    x is not None for x in [vram_before, vram_after]
                )
                else None,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                n_predict=n_predict,
                strict_ciap_filter=int(strict_ciap),
            )
            rows.append(row)
            if save_raw:
                raw_path = raw_dir / f"{case_id}_run{run_idx}.json"
                raw_path.write_text(
                    json.dumps(
                        {"prompt": prompt, "response": content, "parsed": parsed},
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )

    runs_df = pd.DataFrame([asdict(x) for x in rows])
    for col in ("raw_ciap_codes", "ciap_codes"):
        runs_df[col] = runs_df[col].apply(json.dumps)

    cons_rows = []
    for case_id, grp in runs_df.groupby("case_id"):
        sets = [
            set(json.loads(x) if isinstance(x, str) else x) for x in grp["ciap_codes"].tolist()
        ]
        if len(sets) <= 1:
            jac = 1.0
        else:
            pairs = list(itertools.combinations(sets, 2))
            jac = float(sum(_jaccard(a, b) for a, b in pairs) / len(pairs))
        exact_consensus = int(len(sets) >= 1 and all(s == sets[0] for s in sets))
        cons_rows.append(
            {
                "model_id": model_id,
                "case_id": case_id,
                "consistency_jaccard": jac,
                "exact_consensus_rate": exact_consensus,
            }
        )
    cons_df = pd.DataFrame(cons_rows)
    return runs_df, cons_df


def aggregate_model_summary(
    runs_df: pd.DataFrame,
    cons_df: pd.DataFrame,
    model_cfg: dict[str, Any],
    infer_cfg: dict[str, Any],
    n_cases: int,
) -> dict[str, Any]:
    lat = runs_df.loc[runs_df["is_timeout_or_error"] == 0, "latency_ms"]
    valid_codes_rate = float(
        (runs_df["n_codes_valid_ciap"] == runs_df["n_codes_raw"]).mean()
        if len(runs_df)
        else 0.0
    )
    return {
        "model_id": model_cfg["id"],
        "display_name": model_cfg.get("display_name", model_cfg["id"]),
        "gguf_file": model_cfg.get("gguf_file"),
        "quantization": model_cfg.get("quantization"),
        "context_size": model_cfg.get("context_size"),
        "url": model_cfg.get("url"),
        "device_hint": model_cfg.get("device_hint"),
        "n_cases": n_cases,
        "n_records": int(len(runs_df)),
        "expected_records": n_cases * int(infer_cfg["runs_per_case"]),
        "strict_ciap_filter": int(infer_cfg["strict_ciap_filter"]),
        "temperature": infer_cfg["temperature"],
        "top_p": infer_cfg["top_p"],
        "top_k": infer_cfg["top_k"],
        "n_predict": infer_cfg["n_predict"],
        "backend": infer_cfg["backend"],
        "valid_json_rate": float(runs_df["valid_json"].mean()),
        "field_completeness_rate": float(runs_df["has_required_field"].mean()),
        "ciap_valid_rate": valid_codes_rate,
        "hallucination_rate": float((runs_df["n_hallucinated_any"] > 0).mean()),
        "hallucination_cid10_rate": float((runs_df["n_cid10_like"] > 0).mean()),
        "hallucination_invalid_format_rate": float((runs_df["n_invalid_format"] > 0).mean()),
        "hallucination_not_in_ontology_rate": float((runs_df["n_not_in_ontology"] > 0).mean()),
        "failure_timeout_rate": float(runs_df["is_timeout_or_error"].mean()),
        "latency_ms_mean": float(lat.mean()) if len(lat) else None,
        "latency_ms_std": float(lat.std(ddof=0)) if len(lat) else None,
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
    }


def write_latex_table(summary_df: pd.DataFrame, path: Path) -> None:
    cols = [
        ("modelo", "display_name"),
        ("JSON valido", "valid_json_rate"),
        ("CIAP validos", "ciap_valid_rate"),
        ("Alucinacao", "hallucination_rate"),
        ("Consist. Jaccard", "consistency_jaccard_mean"),
        ("Latencia p50 (ms)", "latency_ms_p50"),
        ("VRAM max (MB)", "vram_mb_peak_max"),
    ]
    lines = [
        "% Gerado automaticamente — benchmark SLM v2-stable",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Benchmark de extracao CIAP-2 (coorte v2-stable, 120 casos, 3 repeticoes).}",
        "\\label{tab:slm-benchmark-v2-stable}",
        "\\footnotesize",
        "\\begin{tabular}{lrrrrrr}",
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


def write_plots(summary_df: pd.DataFrame, fig_dir: Path) -> None:
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    models = summary_df["display_name"].tolist()
    x = np.arange(len(models))

    def _bar(metric: str, title: str, fname: str, ylabel: str) -> None:
        fig, ax = plt.subplots(figsize=(9, 4))
        vals = summary_df[metric].fillna(0).tolist()
        ax.bar(x, vals, color="#4C72B0")
        ax.set_xticks(x, models, rotation=25, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(fig_dir / fname, dpi=150)
        plt.close(fig)

    _bar("valid_json_rate", "Taxa de JSON valido", "fig_json_valido.png", "Proporcao")
    _bar("hallucination_rate", "Taxa de alucinacao (qualquer)", "fig_alucinacao.png", "Proporcao")
    _bar("consistency_jaccard_mean", "Consistencia (Jaccard medio)", "fig_consistencia.png", "Jaccard")
    lat = summary_df["latency_ms_p50"].fillna(0)
    _bar("latency_ms_p50", "Latencia p50", "fig_latencia_p50.png", "ms")


def _operational_score(row: pd.Series) -> float:
    """Score composto: robustez estrutural + consistencia - alucinacao - latencia normalizada."""
    lat = float(row.get("latency_ms_p50") or 0.0)
    lat_penalty = min(lat / 30000.0, 1.0)  # ~30s p50 => penalidade maxima
    return (
        0.35 * float(row["valid_json_rate"])
        + 0.25 * float(row["ciap_valid_rate"])
        + 0.25 * float(row["consistency_jaccard_mean"])
        - 0.10 * float(row["hallucination_rate"])
        - 0.05 * lat_penalty
    )


def write_text_summary(summary_df: pd.DataFrame, meta: dict[str, Any], path: Path) -> None:
    best_json = summary_df.sort_values("valid_json_rate", ascending=False).iloc[0]
    best_cons = summary_df.sort_values("consistency_jaccard_mean", ascending=False).iloc[0]
    best_hall = summary_df.sort_values("hallucination_rate", ascending=True).iloc[0]
    best_lat = summary_df.sort_values("latency_ms_p50", ascending=True).iloc[0]
    scored = summary_df.copy()
    scored["operational_score"] = scored.apply(_operational_score, axis=1)
    best_bal = scored.sort_values("operational_score", ascending=False).iloc[0]

    lines = [
        "# Resumo — Benchmark SLM v2-stable (extracao CIAP-2)",
        "",
        f"- Run ID: `{meta['run_id']}`",
        f"- Coorte: {meta['cohort']['name']} (registro >= {meta['cohort']['registration_start']})",
        f"- Amostra: {meta['sampling']['n_cases']} casos, estratificada por `{meta['sampling']['stratify_column']}`, seed={meta['sampling']['random_state']}",
        f"- Inferencia: temperature={meta['inference']['temperature']}, top_p={meta['inference']['top_p']}, n_predict={meta['inference']['n_predict']}, runs/caso={meta['inference']['runs_per_case']}",
        "",
        "## Ranking por criterio",
        f"- Maior JSON valido: **{best_json['display_name']}** ({best_json['valid_json_rate']:.3f})",
        f"- Maior consistencia (Jaccard): **{best_cons['display_name']}** ({best_cons['consistency_jaccard_mean']:.3f})",
        f"- Menor alucinacao: **{best_hall['display_name']}** ({best_hall['hallucination_rate']:.3f})",
        f"- Menor latencia p50: **{best_lat['display_name']}** ({best_lat['latency_ms_p50']:.0f} ms)",
        f"- Melhor equilibrio (score composto): **{best_bal['display_name']}** (score={best_bal['operational_score']:.3f})",
        "",
        "## Recomendacao operacional",
        "",
        f"**Sugestao para pipelines downstream** (classificacao de especialidade + extracao CIAP): "
        f"**{best_bal['display_name']}** (`{best_bal['model_id']}`), por equilibrio entre JSON valido "
        f"({best_bal['valid_json_rate']:.3f}), CIAP validos ({best_bal['ciap_valid_rate']:.3f}), "
        f"consistencia Jaccard ({best_bal['consistency_jaccard_mean']:.3f}) e alucinacao "
        f"({best_bal['hallucination_rate']:.3f}). Validar VRAM maxima nesta rodada antes de fixar 7B em producao.",
        "",
        "## Trade-offs",
        "",
        "- Robustez estrutural (JSON + CIAP valido) vs latencia.",
        "- Consistencia (Jaccard) vs diversidade de codigos sugeridos.",
        "- VRAM: modelos maiores podem falhar ou competir com contexto 4096 + n_predict=256.",
        "",
        "## Tabela agregada",
        "",
        "```\n" + summary_df.to_string(index=False) + "\n```",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO / "teleconsultations" / "slm_benchmark_v2_stable_config.json",
    )
    parser.add_argument(
        "--cohort-csv",
        type=Path,
        default=None,
        help="CSV interno (default: data/internal/teleconsultations_internal.csv)",
    )
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument(
        "--models",
        type=str,
        default="",
        help="IDs separados por virgula; vazio = todos do config",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Diretorio de saida (reutiliza amostra se sample_120_cases.csv existir).",
    )
    parser.add_argument("--save-raw", action="store_true", help="Salvar JSON por inferencia")
    parser.add_argument(
        "--skip-optional",
        action="store_true",
        help="Ignora modelos marcados como optional no config (nenhum por padrao).",
    )
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    sample_path_name = "sample_120_cases.csv"
    if args.output_dir:
        out_root = Path(args.output_dir)
        run_id = out_root.name.replace("slm_benchmark_v2_stable_", "") or out_root.name
    else:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_root = (
            REPO
            / "teleconsultations"
            / "processed"
            / "experiments"
            / f"slm_benchmark_v2_stable_{run_id}"
        )
    out_root.mkdir(parents=True, exist_ok=True)

    cohort = load_v2_stable_cohort(csv_path=args.cohort_csv, cohort_cfg=cfg["cohort"])
    existing_sample_csv = out_root / sample_path_name
    if existing_sample_csv.is_file():
        sample_export = pd.read_csv(existing_sample_csv)
        sample = pd.DataFrame(
            {
                "case_id": sample_export["case_id"].astype(str),
                "specialty_label": sample_export["especialidade"].astype(str),
                "primary_text": sample_export["primary_text"].astype(str),
            }
        )
        print(f"[ok] Reutilizando amostra existente: {existing_sample_csv}")
    else:
        sample = stratified_sample(
            cohort,
            n_cases=int(cfg["sampling"]["n_cases"]),
            label_col=cfg["sampling"]["stratify_column"],
            random_state=int(cfg["sampling"]["random_state"]),
            sample_tag=cfg["sampling"]["sample_tag"],
        )
        if sample["case_id"].nunique() != len(sample):
            raise RuntimeError("Amostra com case_id duplicado.")
        sample_export = build_sample_export(sample, cfg["sampling"]["sample_tag"])
        sample_export.to_csv(existing_sample_csv, index=False, encoding="utf-8")
        dist = specialty_distribution_table(
            sample, cohort, cfg["sampling"]["stratify_column"]
        )
        dist.to_csv(
            out_root / "sample_specialty_distribution.csv", index=False, encoding="utf-8"
        )
        print(f"[ok] Amostra: {existing_sample_csv} ({len(sample)} casos)")
        print(dist.head(10).to_string(index=False))

    meta_path = out_root / "benchmark_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        meta = {
            "run_id": run_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "prompt_template": PROMPT_TEMPLATE,
            "cohort": cfg["cohort"],
            "sampling": cfg["sampling"],
            "inference": cfg["inference"],
            "hardware_reference": cfg.get("hardware_reference"),
            "models": cfg["models"],
            "n_cohort_eligible": int(len(cohort)),
            "n_sample": int(len(sample)),
            "n_unique_case_ids": int(sample["case_id"].nunique()),
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.prepare_only:
        print("[ok] Modo prepare-only — inferencias nao executadas.")
        return

    ciap_set = load_ciap2_index(REPO / "ciap2_data.json")["codes"]
    model_filter = {m.strip() for m in args.models.split(",") if m.strip()}
    summaries = []

    for model_cfg in cfg["models"]:
        mid = model_cfg["id"]
        if model_filter and mid not in model_filter:
            continue
        if args.skip_optional and model_cfg.get("optional"):
            print(f"[skip] {mid} (optional)")
            continue
        print(f"[run] {mid} ...")
        model_dir = out_root / "by_model" / mid
        model_dir.mkdir(parents=True, exist_ok=True)
        runs_df, cons_df = run_model_benchmark(
            sample=sample,
            model_cfg=model_cfg,
            infer_cfg=cfg["inference"],
            ciap_set=ciap_set,
            out_model_dir=model_dir,
            save_raw=args.save_raw,
        )
        expected = int(cfg["sampling"]["n_cases"]) * int(cfg["inference"]["runs_per_case"])
        if len(runs_df) != expected:
            raise RuntimeError(f"{mid}: esperado {expected} inferencias, obteve {len(runs_df)}")
        runs_df.to_csv(model_dir / "runs_detailed.csv", index=False, encoding="utf-8")
        cons_df.to_csv(model_dir / "consistency_by_case.csv", index=False, encoding="utf-8")
        summary = aggregate_model_summary(
            runs_df, cons_df, model_cfg, cfg["inference"], int(cfg["sampling"]["n_cases"])
        )
        pd.DataFrame([summary]).to_csv(model_dir / "summary_model.csv", index=False, encoding="utf-8")
        summaries.append(summary)

    if not summaries:
        print("[warn] Nenhum modelo executado. Verifique servidores llama.cpp ou --models.")
        return

    # Mesclar summaries de execucoes parciais (suite: um modelo por vez)
    agg_path = out_root / "aggregate_summary.csv"
    if agg_path.is_file():
        prev = pd.read_csv(agg_path)
        summaries_df = pd.DataFrame(summaries)
        summary_df = (
            pd.concat([prev, summaries_df], ignore_index=True)
            .drop_duplicates(subset=["model_id"], keep="last")
        )
    else:
        summary_df = pd.DataFrame(summaries)

    summary_df = summary_df.sort_values(
        ["valid_json_rate", "consistency_jaccard_mean", "hallucination_rate"],
        ascending=[False, False, True],
    )
    summary_df.to_csv(out_root / "aggregate_summary.csv", index=False, encoding="utf-8")
    write_latex_table(summary_df, out_root / "tabela_resumo_benchmark.tex")
    write_plots(summary_df, out_root / "figures")
    write_text_summary(summary_df, meta, out_root / "RESUMO_BENCHMARK.md")
    print(f"[ok] Resultados em {out_root}")


if __name__ == "__main__":
    main()

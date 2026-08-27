"""Shared sampling and llama.cpp helpers for the specialty SLM benchmark.

These helpers originally lived next to a CIAP-2 extraction runner. They remain
here only to support the retained specialty JSON screening (cohort load,
stratified sample, GGUF HTTP calls, resource probes).
"""

from __future__ import annotations

import ast
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from teleconsultations.dataset import build_classification_table, load_internal  # noqa: E402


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
        if s in {"done", "closed", "finished", "finalizado", "concluido", "conclu├¡da"}:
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

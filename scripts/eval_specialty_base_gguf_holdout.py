"""
Eval base via GGUF/llama.cpp no holdout random (mesmo protocolo JSON v3).

Uso:
  python scripts/eval_specialty_base_gguf_holdout.py --model-id qwen2.5_7b_q4
  python scripts/eval_specialty_base_gguf_holdout.py --model-id qwen2.5_7b_q4 --max-eval-samples 5
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from teleconsultations.slm_benchmark_specialty_prompt import (  # noqa: E402
    PROMPT_VERSION_CHAT_JSON_V3,
    build_chat_messages,
    call_llama_cpp_chat,
    extract_json_object,
    coerce_specialty_field,
    is_json_abstention_value,
    strip_specialty_output,
)

DEFAULT_SLM_CFG = REPO / "teleconsultations/slm_benchmark_specialty_config.json"
DEFAULT_HOLDOUT_CFG = REPO / "configs/lora/specialty_random_holdout/qwen2.5_7b.json"
DEFAULT_OUT = REPO / "teleconsultations/processed/experiments/specialty_base_random_holdout"

STEM_BY_MODEL = {
    "qwen2.5_7b_q4": "specialty_rh_qwen25_7b",
}


def _text_column(cfg: dict[str, Any]) -> str:
    return str(cfg.get("dataset", {}).get("text_column", "primary_text"))


def _experiment_tag(holdout_cfg: dict[str, Any], stem: str, n_eval: int, max_eval_samples: int) -> str:
    exp_id = str(holdout_cfg.get("experiment_id", "")).strip()
    if exp_id:
        base = exp_id.replace("_lora", "_base")
        if max_eval_samples > 0:
            return f"{base}_smoke_n{n_eval}"
        return base
    if max_eval_samples > 0:
        return f"{stem}_base_smoke_n{n_eval}"
    return f"{stem}_base"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, obj: dict[str, Any]) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _norm_label(s: str) -> str:
    t = unicodedata.normalize("NFKD", s)
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    t = t.lower().strip()
    t = re.sub(r"[\s\t\r\n]+", " ", t)
    t = re.sub(r"[^a-z0-9à-ÿ ]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _extract_label(generated: str, known_labels: set[str]) -> str:
    txt = strip_specialty_output(generated)
    by_norm = {_norm_label(lbl): lbl for lbl in known_labels}
    sorted_labels = sorted(known_labels, key=lambda x: len(_norm_label(x)), reverse=True)
    for clean in reversed([ln.strip() for ln in txt.splitlines() if ln.strip()]):
        clean = clean.strip(" .,:;\"'`-")
        c_norm = _norm_label(clean)
        if c_norm in by_norm:
            return by_norm[c_norm]
        for raw_lbl in sorted_labels:
            if _norm_label(raw_lbl) in c_norm or c_norm in _norm_label(raw_lbl):
                return raw_lbl
    return "Sem sugestao"


def _critical_recall(y_true: list[str], y_pred: list[str], critical: list[str]) -> float | None:
    if not critical:
        return None
    labels = sorted(set(y_true) | set(y_pred))
    idx = {l: i for i, l in enumerate(labels)}
    used = [c for c in critical if c in idx]
    if not used:
        return None
    y_true_i = np.array([idx[x] for x in y_true])
    y_pred_i = np.array([idx.get(x, -1) for x in y_pred])
    mask = y_pred_i >= 0
    return float(
        recall_score(
            y_true_i[mask],
            y_pred_i[mask],
            labels=[idx[x] for x in used],
            average="macro",
            zero_division=0,
        )
    )


def _model_cfg(slm_cfg: dict[str, Any], model_id: str) -> dict[str, Any]:
    for m in slm_cfg.get("models", []):
        if str(m.get("id")) == model_id:
            return m
    raise KeyError(f"Modelo nao encontrado em slm config: {model_id}")


def _load_holdout(cfg: dict[str, Any]) -> tuple[pd.DataFrame, list[str]]:
    ds = cfg["dataset"]
    test_df = pd.read_csv(REPO / ds["test_csv"], encoding="utf-8")
    vocab = json.loads((REPO / ds["specialty_vocab_json"]).read_text(encoding="utf-8"))
    if "specialty_label" not in test_df.columns and "especialidade" in test_df.columns:
        test_df = test_df.rename(columns={"especialidade": "specialty_label"})
    return test_df, list(vocab)


def _predict(content: str, known_labels: set[str]) -> str:
    ok, obj = extract_json_object(content)
    if ok and isinstance(obj, dict) and "specialty" in obj:
        val = coerce_specialty_field(obj["specialty"])
        if is_json_abstention_value(val) or val == "":
            return "Sem sugestao"
        if val in known_labels:
            return val
        return _extract_label(val, known_labels)
    return "Sem sugestao"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default="qwen2.5_7b_q4")
    parser.add_argument("--holdout-config", type=Path, default=DEFAULT_HOLDOUT_CFG)
    parser.add_argument("--slm-config", type=Path, default=DEFAULT_SLM_CFG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-eval-samples", type=int, default=0)
    parser.add_argument("--timeout-s", type=int, default=120)
    args = parser.parse_args()

    stem = STEM_BY_MODEL.get(args.model_id)
    if not stem:
        raise SystemExit(f"Defina STEM_BY_MODEL para {args.model_id}")

    holdout_cfg = _load_json(args.holdout_config)
    slm_cfg = _load_json(args.slm_config)
    model_cfg = _model_cfg(slm_cfg, args.model_id)
    infer_cfg = dict((slm_cfg.get("phases") or {}).get("phase1_screening", {}).get("inference") or {})
    test_df, specialty_list = _load_holdout(holdout_cfg)
    text_col = _text_column(holdout_cfg)
    if args.max_eval_samples > 0:
        test_df = test_df.head(int(args.max_eval_samples))

    known_labels = set(specialty_list)
    crit = list(holdout_cfg.get("evaluation", {}).get("critical_classes", []))
    url = str(model_cfg["url"])
    n_predict = int(infer_cfg.get("n_predict", 64))
    temperature = 0.0
    top_p = float(infer_cfg.get("top_p", 0.95))
    top_k = int(infer_cfg.get("top_k", 40))

    y_true: list[str] = []
    y_pred: list[str] = []
    lat_ms: list[float] = []
    log_every = max(1, min(50, len(test_df) // 10 or 1))

    started = datetime.now(timezone.utc).isoformat()
    print(
        f"[eval-gguf] {stem}_base n={len(test_df)} model={args.model_id} url={url}",
        flush=True,
    )

    for i, (_, row) in enumerate(test_df.iterrows(), start=1):
        text = str(row[text_col])
        label = str(row["specialty_label"])
        messages = build_chat_messages(
            primary_text=text,
            specialty_list=specialty_list,
            prompt_version=PROMPT_VERSION_CHAT_JSON_V3,
            model_id="Qwen/Qwen2.5-7B-Instruct",
        )
        t0 = time.perf_counter()
        content, latency, timed_out = call_llama_cpp_chat(
            completion_url=url,
            messages=messages,
            timeout_s=int(args.timeout_s),
            max_tokens=n_predict,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            force_json_object=True,
        )
        t1 = time.perf_counter()
        lat_ms.append(float(latency if latency else (t1 - t0) * 1000.0))
        pred = _predict(content, known_labels)
        if timed_out or str(content).startswith("REQUEST_"):
            pred = "Sem sugestao"
        y_true.append(label)
        y_pred.append(pred)
        if i == 1 or i % log_every == 0 or i == len(test_df):
            print(f"[eval] {i}/{len(test_df)} lat_ms={lat_ms[-1]:.0f} pred={pred!r}", flush=True)

    finished = datetime.now(timezone.utc).isoformat()
    fallback_rate = float(sum(1 for p in y_pred if p == "Sem sugestao") / max(1, len(y_pred)))
    exp_tag = _experiment_tag(holdout_cfg, stem, len(test_df), int(args.max_eval_samples))
    metrics = {
        "n_eval": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "critical_recall_macro": _critical_recall(y_true, y_pred, crit),
        "fallback_rate": fallback_rate,
        "latency_p50_ms": float(np.percentile(lat_ms, 50)),
        "latency_p95_ms": float(np.percentile(lat_ms, 95)),
        "device": "cuda",
        "backend": "gguf_llama_cpp",
        "mode": "eval_base_no_lora_gguf",
        "experiment_id": exp_tag,
        "text_column": text_col,
        "base_model": str(model_cfg.get("display_name", args.model_id)),
        "gguf_file": model_cfg.get("gguf_file"),
        "lora_enabled": False,
        "prompt_version": PROMPT_VERSION_CHAT_JSON_V3,
        "validation_mode": "random_holdout",
        "cohort_split_id": holdout_cfg.get("dataset", {}).get("cohort_split_id"),
        "started_at": started,
        "finished_at": finished,
    }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = exp_tag
    metrics_path = out_dir / f"{tag}_metrics.json"
    pred_path = out_dir / f"{tag}_predictions.csv"
    _write_json(metrics_path, metrics)
    pd.DataFrame({"y_true": y_true, "y_pred": y_pred}).to_csv(pred_path, index=False, encoding="utf-8")

    print(
        json.dumps(
            {
                "status": "completed",
                "experiment_id": metrics["experiment_id"],
                "accuracy": metrics["accuracy"],
                "metrics_path": str(metrics_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

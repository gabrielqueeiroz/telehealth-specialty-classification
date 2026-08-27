"""
Inferencia manual em lote para SLM + LoRA (dados fora do dataset).

Uso exemplo:
  python teleconsultations/manual_lora_batch_inference.py \
    --config configs/lora/v2_lite_qwen25_3b_explain_20260428.json \
    --input-csv data/manual_cases_20.csv \
    --text-col primary_text \
    --label-col specialty_label \
    --output-csv teleconsultations/processed/experiments/v2_latest_slm_lora/manual_cases_20_predictions.csv \
    --operational-explain
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, recall_score

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from teleconsultations.dataset import build_classification_table, load_internal
from teleconsultations.operational_explain import build_operational_explanation_generation
from teleconsultations.train_lora_hf import (
    _evaluate_generation,
    _format_eval_prompt,
    _load_json,
    _load_model_tokenizer,
    _tokenizer_has_chat_template,
)


def _infer_rows(
    *,
    model: Any,
    tokenizer: Any,
    df: pd.DataFrame,
    known_labels: set[str],
    device: str,
) -> tuple[list[str], list[float]]:
    from teleconsultations.train_lora_hf import _eos_token_ids_for_generate, _extract_label, _strip_generation_artifacts

    y_pred: list[str] = []
    lat_ms: list[float] = []
    max_new_tokens = 32 if _tokenizer_has_chat_template(tokenizer) else 16
    is_phi = "phi" in str(getattr(tokenizer, "name_or_path", "")).lower()

    for _, row in df.iterrows():
        prompt = _format_eval_prompt(tokenizer, str(row["primary_text"]))
        inputs = tokenizer(prompt, return_tensors="pt")
        if device == "cuda":
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
        t0 = time.perf_counter()
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "pad_token_id": tokenizer.eos_token_id,
            "eos_token_id": _eos_token_ids_for_generate(tokenizer),
            "use_cache": False if is_phi else True,
        }
        if is_phi:
            gen_kwargs["repetition_penalty"] = 1.12
        out = model.generate(**inputs, **gen_kwargs)
        t1 = time.perf_counter()
        lat_ms.append((t1 - t0) * 1000.0)
        input_len = int(inputs["input_ids"].shape[1])
        gen_ids = out[0][input_len:]
        gen = _strip_generation_artifacts(tokenizer.decode(gen_ids, skip_special_tokens=True).strip())
        pred = _extract_label(gen, known_labels) if gen else "Sem sugestao"
        y_pred.append(pred)
    return y_pred, lat_ms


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
    y_true_i = y_true_i[mask]
    y_pred_i = y_pred_i[mask]
    return float(
        recall_score(
            y_true_i,
            y_pred_i,
            labels=[idx[x] for x in used],
            average="macro",
            zero_division=0,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--text-col", type=str, default="primary_text")
    parser.add_argument("--label-col", type=str, default="")
    parser.add_argument("--adapter-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--operational-explain", action="store_true")
    parser.add_argument("--no-critical-escalation", action="store_true")
    parser.add_argument("--output-metrics-json", type=Path, default=None)
    args = parser.parse_args()

    cfg = _load_json(args.config)
    exp_id = str(cfg.get("experiment_id", args.config.stem))
    out_root = _ROOT / str(cfg.get("artifacts", {}).get("output_dir", "teleconsultations/processed/experiments/v2_latest_slm_lora"))
    adapter_dir = args.adapter_dir or (out_root / f"{exp_id}_full" / "adapter")
    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"Adapter nao encontrado: {adapter_dir}")

    df = pd.read_csv(args.input_csv, encoding="utf-8")
    if args.text_col not in df.columns:
        raise ValueError(f"Coluna de texto nao encontrada: {args.text_col}")
    work_df = pd.DataFrame({"primary_text": df[args.text_col].astype(str)})

    model, tokenizer, device = _load_model_tokenizer(
        base_model=str(cfg["base_model"]),
        training_cfg=dict(cfg.get("training", {})),
        device_pref=args.device,
    )

    from peft import PeftModel

    model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()

    # Conjunto de classes conhecidas para mapear saida textual do gerador.
    train_table = build_classification_table(
        load_internal(),
        target_mode="single",
        status="completed",
        min_label_count=5,
        with_code_dict=True,
        include_cid10=False,
    )
    known_labels = set(train_table["specialty_label"].astype(str).tolist())

    y_pred, lat_ms = _infer_rows(
        model=model,
        tokenizer=tokenizer,
        df=work_df,
        known_labels=known_labels,
        device=device,
    )

    out_df = df.copy()
    out_df["y_pred"] = y_pred
    out_df["latency_ms"] = np.asarray(lat_ms, dtype=float)

    if args.operational_explain:
        critical_classes = list(cfg.get("evaluation", {}).get("critical_classes", []))
        explain_rows: list[dict[str, Any]] = []
        for pred in y_pred:
            ex = build_operational_explanation_generation(
                predicted_label=str(pred),
                critical_classes=critical_classes,
                escalate_critical=not args.no_critical_escalation,
            )
            explain_rows.append(ex)
        out_df["operational_explanation_json"] = [json.dumps(x, ensure_ascii=False) for x in explain_rows]
        out_df["block_for_human_review"] = [int(bool(x.get("block_for_human_review", False))) for x in explain_rows]
        out_df["block_reasons_json"] = [json.dumps(x.get("block_reasons", []), ensure_ascii=False) for x in explain_rows]

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output_csv, index=False, encoding="utf-8")

    # Se houver rotulo verdadeiro no CSV manual, calcula metricas dessa amostra externa.
    label_col = args.label_col.strip()
    metrics: dict[str, Any] = {
        "n_eval": int(len(out_df)),
        "device": device,
        "adapter_dir": str(adapter_dir),
        "input_csv": str(args.input_csv),
        "output_csv": str(args.output_csv),
        "latency_p50_ms": float(np.percentile(out_df["latency_ms"].values, 50)),
        "latency_p95_ms": float(np.percentile(out_df["latency_ms"].values, 95)),
    }
    if label_col and label_col in out_df.columns:
        y_true = out_df[label_col].astype(str).tolist()
        y_hat = out_df["y_pred"].astype(str).tolist()
        report = classification_report(y_true, y_hat, output_dict=True, zero_division=0)
        crit = _critical_recall(y_true, y_hat, list(cfg.get("evaluation", {}).get("critical_classes", [])))
        metrics.update(
            {
                "accuracy": float(report["accuracy"]),
                "macro_f1": float(report["macro avg"]["f1-score"]),
                "weighted_f1": float(report["weighted avg"]["f1-score"]),
                "critical_recall_macro": crit,
            }
        )

    if args.operational_explain and "block_for_human_review" in out_df.columns:
        metrics["generation_operational_blocked_count"] = int(out_df["block_for_human_review"].sum())
        metrics["generation_operational_blocked_rate"] = float(out_df["block_for_human_review"].mean())

    metrics_path = args.output_metrics_json
    if metrics_path is None:
        metrics_path = args.output_csv.with_name(args.output_csv.stem + "_metrics.json")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(json.dumps({"status": "completed", "output_csv": str(args.output_csv), "metrics_json": str(metrics_path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


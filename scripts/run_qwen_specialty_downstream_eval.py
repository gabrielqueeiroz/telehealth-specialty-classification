"""
Avaliacao downstream: Qwen2.5-3B base vs Qwen2.5-3B + LoRA (classificacao de especialidade).

Nao treina LoRA. Reutiliza adapter existente e coorte v2-stable com holdout temporal.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from teleconsultations.dataset import build_classification_table, load_internal
from teleconsultations.train_lora_hf import (  # noqa: E402
    _cap_clinical_text,
    _eos_token_ids_for_generate,
    _extract_label,
    _load_json,
    _load_model_tokenizer,
    _strip_generation_artifacts,
    _temporal_split,
    _tokenizer_has_chat_template,
)

DEFAULT_LORA_CONFIG = REPO / "configs" / "lora" / "v2_lite_qwen25_3b.json"
DEFAULT_ADAPTER = (
    REPO
    / "teleconsultations"
    / "processed"
    / "experiments"
    / "v2_latest_slm_lora"
    / "v2_lite_qwen25_3b_lora_full"
    / "adapter"
)

PROMPT_TEMPLATE = """Voce e um assistente de apoio a regulacao em telessaude.
Classifique a solicitacao clinica em UMA das especialidades medicas permitidas.
Responda apenas com o nome exato da especialidade.

Especialidades permitidas:
{specialty_list}

Texto clinico:
{primary_text}

Especialidade:"""


def _prepare_raw_internal(df: pd.DataFrame) -> pd.DataFrame:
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


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _gpu_mem_mb() -> float | None:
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


def _ram_mb() -> float | None:
    try:
        import psutil

        return float(psutil.Process().memory_info().rss) / (1024 * 1024)
    except Exception:
        return None


def load_v2_stable_eval_table(
    *,
    csv_path: Path | None,
    cohort_start: str,
    test_size: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    path = csv_path or (REPO / "data" / "internal" / "teleconsultations_internal.csv")
    if not path.is_file():
        path = REPO / "teleconsultations" / "internal" / "teleconsultations_internal.csv"
    raw = _prepare_raw_internal(load_internal(path, prefer_parquet=False))
    full_table = build_classification_table(
        raw,
        target_mode="single",
        status="completed",
        min_label_count=5,
        with_code_dict=False,
        include_cid10=False,
        normalize_specialties=True,
        split_unspecified_neurology=True,
    )
    full_table = full_table.rename(columns={"teleconsultation_id": "case_id"})

    ts = pd.to_datetime(full_table["registration_datetime"], errors="coerce", utc=True)
    v2 = full_table.loc[ts >= pd.Timestamp(cohort_start, tz="UTC")].copy()
    v2 = v2[v2["primary_text"].astype(str).str.strip().ne("")].copy()

    train_v2, test_v2 = _temporal_split(v2, test_size=test_size)

    # Reproducao do split de treino LoRA no snapshot completo (auditoria leakage)
    train_full, test_full = _temporal_split(full_table, test_size=test_size)
    train_ids_full = set(train_full["case_id"].astype(str))
    test_ids_eval = set(test_v2["case_id"].astype(str))
    overlap_train = test_ids_eval & train_ids_full

    audit = {
        "csv_path": str(path.resolve()),
        "cohort_start_utc": cohort_start,
        "n_full_modeling_table": int(len(full_table)),
        "n_pre_cohort_start_in_full": int((ts < pd.Timestamp(cohort_start, tz="UTC")).sum()),
        "n_v2_stable_eval_eligible": int(len(v2)),
        "n_temporal_train_v2": int(len(train_v2)),
        "n_temporal_test_v2": int(len(test_v2)),
        "n_temporal_train_full_snapshot": int(len(train_full)),
        "n_temporal_test_full_snapshot": int(len(test_full)),
        "test_size_fraction": test_size,
        "eval_case_ids_in_lora_train_split_full_snapshot": int(len(overlap_train)),
        "leakage_risk_flag": bool(len(overlap_train) > 0),
        "specialty_vocab_size": int(v2["specialty_label"].nunique()),
        "specialty_vocab": sorted(v2["specialty_label"].astype(str).unique().tolist()),
    }
    return v2, train_v2, test_v2, audit


def _format_prompt(primary_text: str, specialty_list: list[str]) -> str:
    lista = "\n".join(f"- {s}" for s in specialty_list)
    return PROMPT_TEMPLATE.format(
        specialty_list=lista,
        primary_text=_cap_clinical_text(primary_text),
    )


def _format_model_prompt(tokenizer: Any, primary_text: str, specialty_list: list[str]) -> str:
    user_msg = _format_prompt(primary_text, specialty_list).strip()
    if _tokenizer_has_chat_template(tokenizer):
        messages = [{"role": "user", "content": user_msg}]
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )
    return user_msg


@dataclass
class InferConfig:
    temperature: float
    top_p: float
    max_new_tokens: int
    backend: str
    quantization: str
    device: str


def _run_inference(
    *,
    model: Any,
    tokenizer: Any,
    eval_df: pd.DataFrame,
    known_labels: set[str],
    specialty_list: list[str],
    infer_cfg: InferConfig,
) -> pd.DataFrame:
    import torch

    rows: list[dict[str, Any]] = []
    is_phi = "phi" in str(getattr(tokenizer, "name_or_path", "")).lower()

    for _, r in eval_df.iterrows():
        case_id = str(r["case_id"])
        y_true = str(r["specialty_label"])
        text = str(r["primary_text"])
        prompt = _format_model_prompt(tokenizer, text, specialty_list)

        ram_b = _ram_mb()
        vram_b = _gpu_mem_mb()
        inputs = tokenizer(prompt, return_tensors="pt")
        if infer_cfg.device == "cuda":
            inputs = {k: v.to("cuda") for k, v in inputs.items()}

        t0 = time.perf_counter()
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": infer_cfg.max_new_tokens,
            "do_sample": infer_cfg.temperature > 0,
            "temperature": infer_cfg.temperature,
            "top_p": infer_cfg.top_p,
            "pad_token_id": tokenizer.eos_token_id,
            "eos_token_id": _eos_token_ids_for_generate(tokenizer),
            "use_cache": False if is_phi else True,
        }
        if not gen_kwargs["do_sample"]:
            gen_kwargs.pop("temperature", None)
            gen_kwargs.pop("top_p", None)
        if is_phi:
            gen_kwargs["repetition_penalty"] = 1.12

        out = model.generate(**inputs, **gen_kwargs)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        input_len = int(inputs["input_ids"].shape[1])
        gen_ids = out[0][input_len:]
        raw = _strip_generation_artifacts(
            tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        )
        y_pred = _extract_label(raw, known_labels) if raw else "Sem sugestao"
        valid = int(y_pred in known_labels)
        halluc = int(y_pred not in known_labels)

        rows.append(
            {
                "case_id": case_id,
                "split": str(r.get("eval_split", "temporal_test_v2_stable")),
                "specialty_true": y_true,
                "primary_text_hash": _text_hash(text),
                "y_pred_raw": raw,
                "y_pred_normalized": y_pred,
                "valid_label": valid,
                "hallucinated_label": halluc,
                "is_fallback": int(y_pred == "Sem sugestao"),
                "latency_ms": latency_ms,
                "ram_mb_peak": max(x for x in [_ram_mb(), ram_b] if x is not None)
                if any(x is not None for x in [_ram_mb(), ram_b])
                else None,
                "vram_mb_peak": max(
                    x for x in [_gpu_mem_mb(), vram_b] if x is not None
                )
                if any(x is not None for x in [_gpu_mem_mb(), vram_b])
                else None,
                "temperature": infer_cfg.temperature,
                "top_p": infer_cfg.top_p,
                "max_new_tokens": infer_cfg.max_new_tokens,
                "quantization": infer_cfg.quantization,
                "backend": infer_cfg.backend,
                "device": infer_cfg.device,
            }
        )
    return pd.DataFrame(rows)


def _compute_metrics(
    pred_df: pd.DataFrame,
    known_labels: set[str],
    model_id: str,
) -> dict[str, Any]:
    y_true = pred_df["specialty_true"].astype(str).tolist()
    y_pred = pred_df["y_pred_normalized"].astype(str).tolist()
    labels_sorted = sorted(known_labels)
    # Inclui fallback no vocabulario de metricas (evita KeyError no classification_report).
    labels_metrics = sorted(set(labels_sorted) | {"Sem sugestao"})

    report = classification_report(
        y_true,
        y_pred,
        labels=labels_metrics,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels_sorted)

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(
        f1_score(y_true, y_pred, labels=labels_sorted, average="macro", zero_division=0)
    )
    weighted_f1 = float(
        f1_score(y_true, y_pred, labels=labels_sorted, average="weighted", zero_division=0)
    )

    return {
        "model_id": model_id,
        "n_eval": len(pred_df),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "valid_label_rate": float(pred_df["valid_label"].mean()),
        "hallucination_label_rate": float(pred_df["hallucinated_label"].mean()),
        "fallback_rate": float(pred_df["is_fallback"].mean()),
        "latency_ms_mean": float(pred_df["latency_ms"].mean()),
        "latency_ms_p50": float(pred_df["latency_ms"].quantile(0.5)),
        "latency_ms_std": float(pred_df["latency_ms"].std(ddof=0)),
        "ram_mb_peak_mean": float(pred_df["ram_mb_peak"].dropna().mean())
        if pred_df["ram_mb_peak"].notna().any()
        else None,
        "vram_mb_peak_max": float(pred_df["vram_mb_peak"].dropna().max())
        if pred_df["vram_mb_peak"].notna().any()
        else None,
        "classification_report": report,
        "confusion_matrix_labels": labels_sorted,
        "confusion_matrix": cm.tolist(),
    }


def _write_latex_compare(summary_df: pd.DataFrame, path: Path) -> None:
    lines = [
        "% Gerado automaticamente — Qwen base vs LoRA (especialidade)",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Classificacao de especialidade: Qwen2.5-3B base vs +LoRA (v2-stable, holdout temporal).}",
        "\\label{tab:qwen-specialty-downstream}",
        "\\footnotesize",
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        "Modelo & Acc. & Macro-F1 & Weighted-F1 & Bal. Acc. & Fallback & p50 (ms) \\\\",
        "\\midrule",
    ]
    for _, row in summary_df.iterrows():
        lines.append(
            f"{row['display_name']} & "
            f"{row['accuracy']:.3f} & {row['macro_f1']:.3f} & {row['weighted_f1']:.3f} & "
            f"{row['balanced_accuracy']:.3f} & {row['fallback_rate']:.3f} & "
            f"{row['latency_ms_p50']:.0f} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_confusion_csv(cm: list[list[int]], labels: list[str], path: Path) -> None:
    df = pd.DataFrame(cm, index=labels, columns=labels)
    df.index.name = "true_label"
    df.to_csv(path, encoding="utf-8")


def _write_report_md(
    *,
    summary_df: pd.DataFrame,
    meta: dict[str, Any],
    path: Path,
) -> None:
    base = summary_df[summary_df["model_id"] == "qwen25_3b_base"].iloc[0]
    lora = summary_df[summary_df["model_id"] == "qwen25_3b_lora"].iloc[0]
    d_f1 = lora["macro_f1"] - base["macro_f1"]
    d_lat = lora["latency_ms_p50"] - base["latency_ms_p50"]

    lines = [
        "# Relatorio — Classificacao de especialidade (Qwen 3B base vs +LoRA)",
        "",
        f"- Run: `{meta['run_id']}`",
        f"- Coorte avaliacao: v2-stable (>= {meta['cohort_start_utc']})",
        f"- Casos avaliados: {meta['n_eval_test']} (holdout temporal test)",
        f"- Adapter LoRA: `{meta['lora_adapter_dir']}`",
        f"- Config treino LoRA: `{meta['lora_config_path']}`",
        "",
        "## Auditoria metodologica",
        "",
        f"- Snapshot CSV: `{meta['training_audit']['csv_path']}`",
        f"- Registros antes de {meta['cohort_start_utc']} no snapshot completo: "
        f"**{meta['training_audit']['n_pre_cohort_start_in_full']}**",
        f"- Treino LoRA (reproducao split 80/20 no snapshot completo): "
        f"**{meta['training_audit']['n_temporal_train_full_snapshot']}** casos",
        f"- Casos de teste v2-stable que aparecem no treino LoRA reproduzido: "
        f"**{meta['training_audit']['eval_case_ids_in_lora_train_split_full_snapshot']}**",
        f"- Flag risco leakage: **{meta['training_audit']['leakage_risk_flag']}**",
        "",
        "## Resultados",
        "",
        f"| Modelo | Macro-F1 | Acc. | Fallback | p50 ms | VRAM max |",
        f"|--------|----------|------|----------|--------|----------|",
        f"| Base | {base['macro_f1']:.3f} | {base['accuracy']:.3f} | {base['fallback_rate']:.3f} | "
        f"{base['latency_ms_p50']:.0f} | {base.get('vram_mb_peak_max', 'n/a')} |",
        f"| +LoRA | {lora['macro_f1']:.3f} | {lora['accuracy']:.3f} | {lora['fallback_rate']:.3f} | "
        f"{lora['latency_ms_p50']:.0f} | {lora.get('vram_mb_peak_max', 'n/a')} |",
        "",
        f"Delta macro-F1 (LoRA - base): **{d_f1:+.3f}**",
        f"Delta latencia p50: **{d_lat:+.0f} ms**",
        "",
        "## Recomendacao",
        "",
        "Preferir **Qwen 3B + LoRA** se macro-F1/balanced accuracy superarem o base sem "
        "aumento relevante de fallback ou latencia inaceitavel para o fluxo de regulacao.",
        "",
        "## Nota backbone",
        "",
        meta.get("backbone_note", ""),
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lora-config", type=Path, default=DEFAULT_LORA_CONFIG)
    parser.add_argument("--adapter-dir", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--cohort-csv", type=Path, default=None)
    parser.add_argument("--cohort-start", default="2025-01-01")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--max-samples", type=int, default=None, help="Limite p/ smoke")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Reutiliza diretorio e pula modelos ja com runs_detailed_*.csv",
    )
    parser.add_argument("--only-model", choices=["base", "lora", "both"], default="both")
    args = parser.parse_args()

    if not args.adapter_dir.is_dir():
        raise FileNotFoundError(f"Adapter LoRA nao encontrado: {args.adapter_dir}")

    lora_cfg = _load_json(args.lora_config)
    if args.output_dir:
        out_root = Path(args.output_dir)
        run_id = out_root.name.replace("qwen_specialty_downstream_", "")
    else:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_root = (
            REPO
            / "teleconsultations"
            / "processed"
            / "experiments"
            / f"qwen_specialty_downstream_{run_id}"
        )
    out_root.mkdir(parents=True, exist_ok=True)

    _v2, _train_v2, test_v2, audit = load_v2_stable_eval_table(
        csv_path=args.cohort_csv,
        cohort_start=args.cohort_start,
        test_size=args.test_size,
    )
    test_v2 = test_v2.copy()
    test_v2["eval_split"] = "temporal_test_v2_stable"
    if args.max_samples:
        test_v2 = test_v2.head(args.max_samples)

    known_labels = set(test_v2["specialty_label"].astype(str).tolist())
    specialty_list = sorted(known_labels)

    eval_panel = test_v2[
        ["case_id", "specialty_label", "primary_text", "eval_split", "registration_datetime"]
    ].copy()
    eval_panel["primary_text_hash"] = eval_panel["primary_text"].map(_text_hash)
    eval_panel.to_csv(out_root / "eval_panel.csv", index=False, encoding="utf-8")

    base_model = lora_cfg["base_model"]
    tr_cfg = lora_cfg["training"]
    infer_common = InferConfig(
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
        backend="transformers_generate",
        quantization="4bit_nf4" if tr_cfg.get("load_in_4bit") else "fp16/fp32",
        device=args.device,
    )

    meta: dict[str, Any] = {
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "task": "specialty_classification_downstream",
        "cohort_start_utc": args.cohort_start,
        "n_eval_test": int(len(test_v2)),
        "lora_config_path": str(args.lora_config.resolve()),
        "lora_adapter_dir": str(args.adapter_dir.resolve()),
        "lora_training_dataset_name": lora_cfg.get("dataset", {}).get("name"),
        "lora_training_same_conditions_as_v1": lora_cfg.get("dataset", {}).get(
            "same_conditions_as_v1"
        ),
        "lora_training_filters": {
            "status": "completed",
            "min_label_count": 5,
            "target_mode": "single",
            "normalize_specialties": True,
        },
        "lora_training_temporal_protocol": {
            "method": "temporal_holdout_by_registration_datetime",
            "test_size": args.test_size,
            "train_n_reproduced_full_snapshot": audit["n_temporal_train_full_snapshot"],
            "test_n_reproduced_full_snapshot": audit["n_temporal_test_full_snapshot"],
        },
        "training_audit": audit,
        "eval_protocol": {
            "prompt_template": PROMPT_TEMPLATE,
            "specialty_vocab_closed": specialty_list,
            "one_inference_per_case": True,
        },
        "inference": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_new_tokens": args.max_new_tokens,
            "base_model_hf": base_model,
            "gguf_reference_benchmark": "Qwen2.5-3B-Instruct-Q4_K_M.gguf",
        },
        "backbone_note": (
            "LoRA exige backbone HuggingFace (Qwen/Qwen2.5-3B-Instruct, QLoRA 4-bit). "
            "O GGUF Q4_K_M do benchmark semantico e o mesmo modelo em outro runtime (llama.cpp); "
            "esta rodada compara base HF vs base HF+adapter, nao GGUF."
        ),
    }
    (out_root / "experiment_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    summaries: list[dict[str, Any]] = []

    model_jobs: list[tuple[str, bool]] = []
    if args.only_model in ("both", "base"):
        model_jobs.append(("qwen25_3b_base", False))
    if args.only_model in ("both", "lora"):
        model_jobs.append(("qwen25_3b_lora", True))

    for model_id, use_lora in model_jobs:
        detail_path = out_root / f"runs_detailed_{model_id}.csv"
        if detail_path.is_file():
            print(f"[skip] {model_id} — {detail_path} ja existe")
            pred_df = pd.read_csv(detail_path)
            metrics = _compute_metrics(pred_df, known_labels, model_id)
            metrics["display_name"] = (
                "Qwen2.5-3B + LoRA" if use_lora else "Qwen2.5-3B base (HF 4-bit)"
            )
            per_class = pd.DataFrame(metrics.pop("classification_report")).T
            per_class.to_csv(
                out_root / f"per_class_metrics_{model_id}.csv", encoding="utf-8"
            )
            cm_labels = metrics.pop("confusion_matrix_labels")
            cm = metrics.pop("confusion_matrix")
            _write_confusion_csv(
                cm, cm_labels, out_root / f"confusion_matrix_{model_id}.csv"
            )
            summaries.append({k: v for k, v in metrics.items()})
            continue

        print(f"[run] {model_id} ...")
        model, tokenizer, device = _load_model_tokenizer(
            base_model=base_model,
            training_cfg=tr_cfg,
            device_pref=args.device,
        )
        if use_lora:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(args.adapter_dir))
        model.eval()

        icfg = InferConfig(
            temperature=infer_common.temperature,
            top_p=infer_common.top_p,
            max_new_tokens=infer_common.max_new_tokens,
            backend=infer_common.backend,
            quantization=infer_common.quantization,
            device=device,
        )
        pred_df = _run_inference(
            model=model,
            tokenizer=tokenizer,
            eval_df=test_v2,
            known_labels=known_labels,
            specialty_list=specialty_list,
            infer_cfg=icfg,
        )
        pred_df.insert(0, "model_id", model_id)
        pred_df.to_csv(
            out_root / f"runs_detailed_{model_id}.csv", index=False, encoding="utf-8"
        )

        metrics = _compute_metrics(pred_df, known_labels, model_id)
        metrics["display_name"] = (
            "Qwen2.5-3B + LoRA" if use_lora else "Qwen2.5-3B base (HF 4-bit)"
        )
        per_class = pd.DataFrame(metrics.pop("classification_report")).T
        per_class.to_csv(
            out_root / f"per_class_metrics_{model_id}.csv", encoding="utf-8"
        )
        cm_labels = metrics.pop("confusion_matrix_labels")
        cm = metrics.pop("confusion_matrix")
        _write_confusion_csv(cm, cm_labels, out_root / f"confusion_matrix_{model_id}.csv")

        row = {k: v for k, v in metrics.items() if k != "classification_report"}
        summaries.append(row)
        del model
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass

    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(out_root / "aggregate_summary.csv", index=False, encoding="utf-8")
    _write_latex_compare(summary_df, out_root / "tabela_comparativa_base_vs_lora.tex")
    _write_report_md(summary_df=summary_df, meta=meta, path=out_root / "RELATORIO_DOWNSTREAM.md")

    print(f"[ok] Resultados em {out_root}")
    print(summary_df[["model_id", "macro_f1", "accuracy", "fallback_rate", "latency_ms_p50"]].to_string(index=False))


if __name__ == "__main__":
    main()

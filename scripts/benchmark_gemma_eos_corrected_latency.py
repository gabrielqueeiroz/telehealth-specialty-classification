"""Latency benchmark: Gemma-2-2B + QLoRA with corrected end-of-turn stopping.

NEW computational experiment. Does NOT overwrite:
  - specialty_latency_final_20260818
  - historical predictive results
  - adapters
  - train_lora_hf.py / canonical pipeline

The only generation change vs the historical Gemma latency run is:
  eos_token_id = [1, 107]  # <eos> + <end_of_turn>

Usage:
  python scripts/benchmark_gemma_eos_corrected_latency.py
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import logging
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from teleconsultations.slm_benchmark_specialty_prompt import (  # noqa: E402
    PROMPT_VERSION_CHAT_JSON_V3,
    extract_json_object,
)
from teleconsultations.train_lora_hf import (  # noqa: E402
    _eos_token_ids_for_generate,
    _extract_prediction,
    _format_eval_prompt,
    _load_model_tokenizer,
    _strip_generation_artifacts,
    _tokenize_eval_inputs,
)

SPLIT_ID = "split_20260529_193236"
TEST_CSV = (
    REPO
    / "teleconsultations/processed/experiments/cohort_random_holdout"
    / SPLIT_ID
    / "cohort_test.csv"
)
VOCAB_JSON = TEST_CSV.parent / "vocabulario_14_elegiveis.json"
CONFIG = REPO / "configs/lora/specialty_random_holdout/gemma2_2b.json"
ADAPTER = (
    REPO
    / "teleconsultations/processed/experiments/specialty_lora_random_holdout"
    / "specialty_rh_gemma2_2b_lora_full/adapter"
)
HISTORICAL_CASES = (
    REPO
    / "teleconsultations/processed/experiments/specialty_latency_final_20260818"
    / "gemma_lora"
    / "repeat_1"
    / "cases.csv"
)
DEFAULT_OUT = (
    REPO
    / "teleconsultations/processed/experiments"
    / "specialty_latency_gemma_eos_corrected_20260819"
)
MAX_NEW = 64
MAX_INPUT = 1024
END_OF_TURN = "<end_of_turn>"
EXPECTED_EOS = [1, 107]
EXPECTED_N = 1315
EXPERIMENT_LABEL = "Gemma-2-2B + QLoRA — corrected end-of-turn stopping"

CASE_FIELDS = [
    "case_index",
    "case_id",
    "y_true",
    "y_pred",
    "latency_ms",
    "prompt_tokens",
    "generated_tokens",
    "parse_success",
    "reached_max_new_tokens",
    "stop_token_id",
    "stop_token",
    "error",
    "timestamp",
]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), q))


def _stats_from_latencies(lat_ms: list[float]) -> dict[str, float | int]:
    arr = [float(x) for x in lat_ms]
    n = len(arr)
    if n == 0:
        return {
            "n": 0,
            "mean_ms": float("nan"),
            "std_ms": float("nan"),
            "min_ms": float("nan"),
            "p50_ms": float("nan"),
            "p90_ms": float("nan"),
            "p95_ms": float("nan"),
            "p99_ms": float("nan"),
            "max_ms": float("nan"),
            "total_inference_time_s": 0.0,
            "throughput_cases_per_s": 0.0,
        }
    total_s = float(sum(arr) / 1000.0)
    return {
        "n": n,
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr, ddof=1)) if n > 1 else 0.0,
        "min_ms": float(min(arr)),
        "p50_ms": _percentile(arr, 50),
        "p90_ms": _percentile(arr, 90),
        "p95_ms": _percentile(arr, 95),
        "p99_ms": _percentile(arr, 99),
        "max_ms": float(max(arr)),
        "total_inference_time_s": total_s,
        "throughput_cases_per_s": float(n / total_s) if total_s > 0 else 0.0,
    }


def _as_id_list(eos: int | list[int]) -> list[int]:
    if isinstance(eos, list):
        return [int(x) for x in eos]
    return [int(eos)]


def corrected_eos_ids(tokenizer: Any) -> list[int]:
    ids = _as_id_list(_eos_token_ids_for_generate(tokenizer))
    eot_id = tokenizer.convert_tokens_to_ids(END_OF_TURN)
    unk = tokenizer.unk_token_id
    if isinstance(eot_id, int) and eot_id >= 0 and (unk is None or eot_id != unk):
        if eot_id not in ids:
            ids.append(int(eot_id))
    return ids


def inspect_device_map(model: Any) -> dict[str, Any]:
    hf_device_map = getattr(model, "hf_device_map", None)
    if hf_device_map is None and hasattr(model, "base_model"):
        hf_device_map = getattr(model.base_model, "hf_device_map", None)
    mapping: dict[str, str] = {}
    if isinstance(hf_device_map, dict):
        mapping = {str(k): str(v) for k, v in hf_device_map.items()}
    devices = sorted(set(mapping.values())) if mapping else []
    unexpected = [
        d
        for d in devices
        if d.lower() in {"cpu", "disk"} or d.startswith("disk")
    ]
    return {
        "hf_device_map": mapping,
        "devices": devices,
        "unexpected_cpu_or_disk_offload": unexpected,
        "offload_ok": len(unexpected) == 0,
    }


def _nvidia_mem_mb() -> dict[str, float | None]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        used_s, total_s = out.splitlines()[0].split(",")
        return {"vram_used_mb": float(used_s), "vram_total_mb": float(total_s)}
    except Exception:
        return {"vram_used_mb": None, "vram_total_mb": None}


def _rss_mb() -> float | None:
    try:
        import psutil

        return float(psutil.Process().memory_info().rss / (1024 * 1024))
    except Exception:
        return None


def validate_holdout(test_df: pd.DataFrame) -> dict[str, Any]:
    if len(test_df) != EXPECTED_N:
        raise ValueError(f"Holdout inesperado: n={len(test_df)} (esperado {EXPECTED_N})")
    if "case_id" not in test_df.columns:
        raise ValueError("cohort_test.csv sem case_id")
    holdout_ids = [str(x) for x in test_df["case_id"].tolist()]
    hist = pd.read_csv(HISTORICAL_CASES, encoding="utf-8")
    hist_ids = [str(x) for x in hist["case_id"].tolist()]
    if len(hist_ids) != EXPECTED_N:
        raise ValueError(f"Benchmark histórico Gemma n={len(hist_ids)} (esperado {EXPECTED_N})")
    if holdout_ids != hist_ids:
        raise ValueError(
            "case_id do holdout não coincide em valor/ordem com "
            "specialty_latency_final_20260818/gemma_lora/repeat_1/cases.csv"
        )
    return {
        "n": len(test_df),
        "case_ids_match_historical_gemma_latency": True,
        "order": "cohort_test.csv row order (same as historical Gemma latency cases.csv)",
        "first_case_id": holdout_ids[0],
        "last_case_id": holdout_ids[-1],
        "historical_cases": str(HISTORICAL_CASES),
    }


def save_cases(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CASE_FIELDS, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in CASE_FIELDS})


def setup_logger(run_dir: Path) -> logging.Logger:
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("latency.gemma_eos_corrected")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    logger.propagate = False
    return logger


def infer_one(
    *,
    model: Any,
    tokenizer: Any,
    device: str,
    text: str,
    specialty_list: list[str],
    known: set[str],
    eos_ids: list[int],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    error = ""
    parse_ok = False
    y_pred = "Sem sugestao"
    prompt_tokens = None
    gen_tokens = None
    last_id = None
    last_tok = None
    reached_max = False
    try:
        prompt = _format_eval_prompt(
            tokenizer,
            text,
            specialty_list=specialty_list,
            prompt_version=PROMPT_VERSION_CHAT_JSON_V3,
        )
        inputs = _tokenize_eval_inputs(
            tokenizer,
            prompt,
            max_input_tokens=MAX_INPUT,
            device=device,
        )
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": MAX_NEW,
            "do_sample": False,
            "pad_token_id": tokenizer.eos_token_id,
            "eos_token_id": eos_ids,
            "use_cache": True,
        }
        out = model.generate(**inputs, **gen_kwargs)
        input_len = int(inputs["input_ids"].shape[1])
        gen_ids = out[0][input_len:]
        gen_id_list = [int(x) for x in gen_ids.detach().cpu().tolist()]
        prompt_tokens = input_len
        gen_tokens = len(gen_id_list)
        reached_max = bool(gen_tokens >= MAX_NEW)
        last_id = gen_id_list[-1] if gen_id_list else None
        last_tok = tokenizer.convert_ids_to_tokens(last_id) if last_id is not None else None
        raw = _strip_generation_artifacts(
            tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        )
        parse_ok, _ = extract_json_object(raw)
        y_pred = (
            _extract_prediction(raw, known, prompt_version=PROMPT_VERSION_CHAT_JSON_V3)
            if raw
            else "Sem sugestao"
        )
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        y_pred = "Sem sugestao"
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "y_pred": y_pred,
        "latency_ms": float(latency_ms),
        "prompt_tokens": prompt_tokens,
        "generated_tokens": gen_tokens,
        "parse_success": bool(parse_ok),
        "reached_max_new_tokens": reached_max,
        "stop_token_id": last_id,
        "stop_token": last_tok,
        "error": error,
    }


def token_stats(values: list[float]) -> dict[str, float]:
    a = np.asarray(values, dtype=float)
    return {
        "mean": float(a.mean()) if len(a) else float("nan"),
        "p50": float(np.percentile(a, 50)) if len(a) else float("nan"),
        "p95": float(np.percentile(a, 95)) if len(a) else float("nan"),
        "min": float(a.min()) if len(a) else float("nan"),
        "max": float(a.max()) if len(a) else float("nan"),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--max-eval-samples", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_root = Path(args.out_dir)
    if "specialty_latency_final_20260818" in str(out_root):
        raise SystemExit("Recusa: não gravar neste diretório histórico.")
    out_root.mkdir(parents=True, exist_ok=True)
    run_dir = out_root
    logger = setup_logger(run_dir)

    readme = run_dir / "README.md"
    if not readme.is_file():
        readme.write_text(
            "# Gemma-2-2B + QLoRA — corrected end-of-turn stopping\n\n"
            "Novo benchmark **computacional de latência**.\n\n"
            "- **Não** substitui `specialty_latency_final_20260818`.\n"
            "- **Não** substitui resultados preditivos históricos.\n"
            "- Única alteração vs o Gemma histórico: `eos_token_id = [1, 107]`.\n",
            encoding="utf-8",
        )

    test_df = pd.read_csv(TEST_CSV, encoding="utf-8")
    vocab = json.loads(VOCAB_JSON.read_text(encoding="utf-8"))
    known = set(vocab)
    holdout_info = validate_holdout(test_df)
    if int(args.max_eval_samples) > 0:
        test_df = test_df.head(int(args.max_eval_samples)).copy()
        logger.warning("max-eval-samples=%s — NÃO é o full run", args.max_eval_samples)
    test_df = test_df.reset_index(drop=True)

    cases_path = run_dir / "cases.csv"
    status_path = run_dir / "STATUS"
    status = status_path.read_text(encoding="utf-8").strip().upper() if status_path.is_file() else ""
    if status == "COMPLETED" and not args.force:
        logger.info("Já COMPLETED em %s. Use --force para refazer.", run_dir)
        return

    rows: list[dict[str, Any]] = []
    done_idx: set[int] = set()
    incomplete = status in {"RUNNING", "FAILED"} and cases_path.is_file()
    if (args.resume or incomplete) and not args.force and cases_path.is_file():
        prev = pd.read_csv(cases_path, encoding="utf-8")
        rows = prev.to_dict(orient="records")
        done_idx = {int(r["case_index"]) for r in rows}
        logger.info("Retomando %s casos já gravados", len(rows))
    if args.force:
        rows = []
        done_idx = set()

    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    if cfg.get("base_model") != "google/gemma-2-2b-it":
        raise ValueError(f"base_model inesperado: {cfg.get('base_model')}")
    if not ADAPTER.is_dir():
        raise FileNotFoundError(f"Adapter não encontrado: {ADAPTER}")

    import torch
    from peft import PeftModel

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA não está ativa.")

    status_path.write_text("RUNNING\n", encoding="utf-8")
    started = _now()
    t_load = time.perf_counter()
    model, tokenizer, device = _load_model_tokenizer(
        base_model=cfg["base_model"],
        training_cfg=cfg["training"],
        device_pref="cuda",
    )
    model = PeftModel.from_pretrained(model, str(ADAPTER))
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.eval()
    load_s = time.perf_counter() - t_load

    eos_ids = corrected_eos_ids(tokenizer)
    if eos_ids != EXPECTED_EOS:
        raise RuntimeError(f"EOS efetivo {eos_ids} != esperado {EXPECTED_EOS}")
    if device != "cuda":
        raise RuntimeError(f"device={device}, esperado cuda")

    eot_id = int(tokenizer.convert_tokens_to_ids(END_OF_TURN))
    device_info = inspect_device_map(model)
    if not device_info["offload_ok"]:
        raise RuntimeError(
            f"Offload CPU/disk inesperado: {device_info['unexpected_cpu_or_disk_offload']}"
        )

    mem = _nvidia_mem_mb()
    preflight = {
        "experiment": "specialty_latency_gemma_eos_corrected_20260819",
        "label": EXPERIMENT_LABEL,
        "not_a_replacement_for": [
            "specialty_latency_final_20260818",
            "historical predictive results",
            "canonical train_lora_hf.py EOS helper",
        ],
        "only_difference_vs_historical_gemma_latency": "eos_token_id=[1, 107]",
        "holdout": holdout_info,
        "cuda_available": True,
        "device": device,
        "base_model": cfg["base_model"],
        "adapter_dir": str(ADAPTER),
        "quantization": "4-bit NF4 (bitsandbytes)",
        "bnb_4bit_quant_type": cfg["training"].get("bnb_4bit_quant_type"),
        "bnb_4bit_compute_dtype": cfg["training"].get("bnb_4bit_compute_dtype"),
        "device_map_config": cfg["training"].get("inference_device_map", "auto"),
        "device_map_runtime": device_info,
        "canonical_eos_helper_would_use": _as_id_list(_eos_token_ids_for_generate(tokenizer)),
        "eos_token_id_used": eos_ids,
        "eos_token": tokenizer.eos_token,
        "end_of_turn_id": eot_id,
        "tokenizer_name_or_path": str(getattr(tokenizer, "name_or_path", "")),
        "max_new_tokens": MAX_NEW,
        "max_input_tokens": MAX_INPUT,
        "do_sample": False,
        "use_cache": True,
        "prompt_version": PROMPT_VERSION_CHAT_JSON_V3,
        "batch_size": 1,
        "sequential": True,
        "warmup_cases": int(args.warmup),
        "warmup_excluded_from_stats": True,
        "latency_definition": (
            "perf_counter from start of per-request processing (prompt/template) "
            "through parsing/class output. Model load excluded."
        ),
        "model_load_time_s": float(load_s),
        "vram_after_load_mb": mem["vram_used_mb"],
        "rss_after_load_mb": _rss_mb(),
        "preflight_ok": True,
        "started_at": started,
    }
    _write_json(run_dir / "preflight.json", preflight)
    logger.info(
        "Preflight OK n=%s eos=%s device=%s load=%.1fs vram=%s adapter=%s",
        len(test_df),
        eos_ids,
        device,
        load_s,
        mem["vram_used_mb"],
        ADAPTER.name,
    )

    n_total = len(test_df)
    n_warm = min(int(args.warmup), n_total)
    if done_idx:
        n_warm = min(n_warm, 3)
    logger.info("Warm-up: %s casos (não entram nas estatísticas)", n_warm)
    for i in range(n_warm):
        infer_one(
            model=model,
            tokenizer=tokenizer,
            device=device,
            text=str(test_df.iloc[i]["primary_text"]),
            specialty_list=vocab,
            known=known,
            eos_ids=eos_ids,
        )

    vram_peak = mem["vram_used_mb"]
    log_every = max(1, min(50, n_total // 10 or 1))
    try:
        for i, row in test_df.iterrows():
            case_index = int(i)
            if case_index in done_idx:
                continue
            result = infer_one(
                model=model,
                tokenizer=tokenizer,
                device=device,
                text=str(row["primary_text"]),
                specialty_list=vocab,
                known=known,
                eos_ids=eos_ids,
            )
            rec = {
                "case_index": case_index,
                "case_id": str(row["case_id"]),
                "y_true": str(row["specialty_label"]),
                "y_pred": result["y_pred"],
                "latency_ms": result["latency_ms"],
                "prompt_tokens": "" if result["prompt_tokens"] is None else int(result["prompt_tokens"]),
                "generated_tokens": ""
                if result["generated_tokens"] is None
                else int(result["generated_tokens"]),
                "parse_success": bool(result["parse_success"]),
                "reached_max_new_tokens": bool(result["reached_max_new_tokens"]),
                "stop_token_id": "" if result["stop_token_id"] is None else int(result["stop_token_id"]),
                "stop_token": result["stop_token"] or "",
                "error": result["error"],
                "timestamp": _now(),
            }
            rows.append(rec)
            done_idx.add(case_index)
            save_cases(cases_path, rows)
            used = _nvidia_mem_mb()["vram_used_mb"]
            if used is not None:
                vram_peak = used if vram_peak is None else max(vram_peak, used)
            n_done = len(rows)
            if n_done == 1 or n_done % log_every == 0 or n_done == n_total:
                logger.info(
                    "[gemma_eos_corrected] %s/%s lat_ms=%.1f gen=%s stop=%r pred=%r",
                    n_done,
                    n_total,
                    result["latency_ms"],
                    result["generated_tokens"],
                    result["stop_token"],
                    result["y_pred"],
                )

        lat = [float(r["latency_ms"]) for r in rows]
        gens = [float(r["generated_tokens"]) for r in rows if str(r["generated_tokens"]) != ""]
        stats = _stats_from_latencies(lat)
        n_max = sum(1 for r in rows if bool(r["reached_max_new_tokens"]))
        n_parse = sum(1 for r in rows if bool(r["parse_success"]))
        n_sem = sum(1 for r in rows if str(r["y_pred"]) == "Sem sugestao")
        stop_counts: dict[str, int] = {}
        for r in rows:
            key = str(r.get("stop_token") or "")
            stop_counts[key] = stop_counts.get(key, 0) + 1
        n_eot = sum(1 for r in rows if str(r.get("stop_token")) == END_OF_TURN)
        n_eos = sum(1 for r in rows if str(r.get("stop_token")) == "<eos>" or r.get("stop_token_id") == 1)

        metrics = {
            "status": "completed",
            "experiment": "specialty_latency_gemma_eos_corrected_20260819",
            "label": EXPERIMENT_LABEL,
            "kind": "computational latency benchmark — corrected EOS",
            "not_a_replacement_for_historical_predictive_or_latency_results": True,
            "pipeline": "gemma_lora_eos_corrected",
            "cohort_split_id": SPLIT_ID,
            "test_csv": str(TEST_CSV),
            "n_holdout_full": EXPECTED_N,
            "case_id_source": "cohort_test.csv row order (case_id column)",
            "warmup_cases": n_warm,
            "warmup_excluded_from_stats": True,
            "runtime": "Hugging Face Transformers + PEFT",
            "quantization": "4-bit NF4 (bitsandbytes)",
            "device": device,
            "prompt_version": PROMPT_VERSION_CHAT_JSON_V3,
            "base_model": cfg["base_model"],
            "adapter_dir": str(ADAPTER),
            "eos_token_id": eos_ids,
            "only_difference_vs_historical": "eos_token_id=[1, 107] instead of [1]",
            "model_load_time_s": float(load_s),
            "vram_after_load_mb": mem["vram_used_mb"],
            "vram_peak_mb": vram_peak,
            "rss_after_load_mb": preflight["rss_after_load_mb"],
            "started_at": started,
            "finished_at": _now(),
            **stats,
            "generation": {
                "max_new_tokens": MAX_NEW,
                "do_sample": False,
                "max_input_tokens": MAX_INPUT,
                "use_cache": True,
                "eos_token_id": eos_ids,
            },
            "generated_tokens": token_stats(gens),
            "n_reached_max_new_tokens": int(n_max),
            "pct_reached_max_new_tokens": float(100.0 * n_max / len(rows)) if rows else float("nan"),
            "parse_success": float(n_parse / len(rows)) if rows else float("nan"),
            "n_sem_sugestao": int(n_sem),
            "n_stop_end_of_turn": int(n_eot),
            "n_stop_eos": int(n_eos),
            "stop_token_counts": stop_counts,
        }
        _write_json(run_dir / "metrics.json", metrics)
        pd.DataFrame(
            [
                {
                    "pipeline": "gemma_lora_eos_corrected",
                    "label": EXPERIMENT_LABEL,
                    "n": stats["n"],
                    "mean_ms": stats["mean_ms"],
                    "std_ms": stats["std_ms"],
                    "p50_ms": stats["p50_ms"],
                    "p90_ms": stats["p90_ms"],
                    "p95_ms": stats["p95_ms"],
                    "p99_ms": stats["p99_ms"],
                    "min_ms": stats["min_ms"],
                    "max_ms": stats["max_ms"],
                    "throughput_cases_per_s": stats["throughput_cases_per_s"],
                    "generated_tokens_mean": metrics["generated_tokens"]["mean"],
                    "generated_tokens_p50": metrics["generated_tokens"]["p50"],
                    "generated_tokens_p95": metrics["generated_tokens"]["p95"],
                    "pct_reached_max_new_tokens": metrics["pct_reached_max_new_tokens"],
                    "parse_success": metrics["parse_success"],
                    "n_sem_sugestao": n_sem,
                    "n_stop_end_of_turn": n_eot,
                    "eos_token_id": str(eos_ids),
                }
            ]
        ).to_csv(run_dir / "latency_summary.csv", index=False, encoding="utf-8")
        status_path.write_text("COMPLETED\n", encoding="utf-8")
        logger.info(
            "Concluído n=%s p50=%.1f gen_p50=%.1f eot=%s max64=%s parse=%.3f",
            stats["n"],
            stats["p50_ms"],
            metrics["generated_tokens"]["p50"],
            n_eot,
            n_max,
            metrics["parse_success"],
        )
    except Exception:
        logger.exception("Falha no benchmark Gemma EOS corrigido")
        status_path.write_text("FAILED\n", encoding="utf-8")
        raise
    finally:
        try:
            del model
        except Exception:
            pass
        gc.collect()
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        except Exception:
            pass


if __name__ == "__main__":
    main()

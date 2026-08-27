"""Diagnostic: Gemma-2-2B QLoRA original EOS vs stop including <end_of_turn>.

Isolated experiment. Does NOT modify canonical train_lora_hf.py or historical
latency artifacts.

Usage:
  python scripts/validate_gemma_eos_stop.py --n 50 --warmup 20
"""
from __future__ import annotations

import argparse
import json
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
DEFAULT_OUT = (
    REPO
    / "teleconsultations/processed/experiments/specialty_latency_gemma_eos_validation"
)
MAX_NEW = 64
MAX_INPUT = 1024
END_OF_TURN = "<end_of_turn>"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _as_id_list(eos: int | list[int]) -> list[int]:
    if isinstance(eos, list):
        return [int(x) for x in eos]
    return [int(eos)]


def audit_tokenizer(tokenizer: Any) -> dict[str, Any]:
    eot_id = tokenizer.convert_tokens_to_ids(END_OF_TURN)
    unk = tokenizer.unk_token_id
    current = _eos_token_ids_for_generate(tokenizer)
    current_list = _as_id_list(current)
    sample_messages = [{"role": "user", "content": "Texto clinico:\nexemplo"}]
    applied_prompt = tokenizer.apply_chat_template(
        sample_messages, tokenize=False, add_generation_prompt=True
    )
    applied_full = tokenizer.apply_chat_template(
        sample_messages
        + [{"role": "assistant", "content": '{"specialty": "Cardiologia"}'}],
        tokenize=False,
        add_generation_prompt=False,
    )
    eot_valid = (
        isinstance(eot_id, int)
        and eot_id >= 0
        and (unk is None or eot_id != unk)
        and END_OF_TURN in tokenizer.all_special_tokens
    )
    return {
        "base_model": "google/gemma-2-2b-it",
        "name_or_path": str(getattr(tokenizer, "name_or_path", "")),
        "eos_token": tokenizer.eos_token,
        "eos_token_id": tokenizer.eos_token_id,
        "bos_token": tokenizer.bos_token,
        "bos_token_id": tokenizer.bos_token_id,
        "pad_token": tokenizer.pad_token,
        "pad_token_id": tokenizer.pad_token_id,
        "unk_token": tokenizer.unk_token,
        "unk_token_id": unk,
        "all_special_tokens": list(tokenizer.all_special_tokens),
        "all_special_ids": [int(x) for x in tokenizer.all_special_ids],
        "end_of_turn_token": END_OF_TURN,
        "end_of_turn_id": int(eot_id) if isinstance(eot_id, int) else eot_id,
        "end_of_turn_is_valid_special": bool(eot_valid),
        "chat_template": tokenizer.chat_template,
        "apply_chat_template_generation_prompt_repr": repr(applied_prompt),
        "apply_chat_template_with_assistant_repr": repr(applied_full),
        "current_eos_token_ids_for_generate": current_list,
        "end_of_turn_in_current_eos": int(eot_id) in current_list,
        "corrected_eos_token_ids": sorted(set(current_list + ([int(eot_id)] if eot_valid else []))),
        "template_notes": (
            "Turns are wrapped as <start_of_turn>{role}\\n{content}<end_of_turn>\\n. "
            "add_generation_prompt appends <start_of_turn>model\\n. "
            "The model is expected to emit the assistant text and then <end_of_turn>. "
            "tokenizer.eos_token is <eos> (id 1), which is distinct from <end_of_turn> (id 107)."
        ),
    }


def corrected_eos_ids(tokenizer: Any) -> list[int]:
    ids = _as_id_list(_eos_token_ids_for_generate(tokenizer))
    eot_id = tokenizer.convert_tokens_to_ids(END_OF_TURN)
    unk = tokenizer.unk_token_id
    if isinstance(eot_id, int) and eot_id >= 0 and (unk is None or eot_id != unk):
        if eot_id not in ids:
            ids.append(int(eot_id))
    return ids


def select_cases(test_df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Stratified sample by specialty_label; stable order by original row index."""
    rng = np.random.RandomState(seed)
    parts: list[pd.DataFrame] = []
    grouped = list(test_df.groupby("specialty_label", sort=True))
    n_groups = len(grouped)
    base = n // n_groups
    extra = n % n_groups
    for i, (_lab, g) in enumerate(grouped):
        take = base + (1 if i < extra else 0)
        take = min(take, len(g))
        idx = rng.choice(g.index.to_numpy(), size=take, replace=False)
        parts.append(test_df.loc[idx])
    out = pd.concat(parts, axis=0)
    out = out.sort_index()
    if len(out) > n:
        out = out.iloc[:n]
    return out.reset_index(drop=False).rename(columns={"index": "holdout_row"})


def _stats(arr: list[float]) -> dict[str, float]:
    a = np.asarray(arr, dtype=float)
    total_s = float(a.sum() / 1000.0) if len(a) else 0.0
    return {
        "n": int(len(a)),
        "mean": float(a.mean()) if len(a) else float("nan"),
        "p50": float(np.percentile(a, 50)) if len(a) else float("nan"),
        "p95": float(np.percentile(a, 95)) if len(a) else float("nan"),
        "min": float(a.min()) if len(a) else float("nan"),
        "max": float(a.max()) if len(a) else float("nan"),
        "throughput_cases_per_s": float(len(a) / total_s) if total_s > 0 else 0.0,
    }


def generate_one(
    *,
    model: Any,
    tokenizer: Any,
    device: str,
    text: str,
    specialty_list: list[str],
    known: set[str],
    eos_ids: int | list[int],
) -> dict[str, Any]:
    t0 = time.perf_counter()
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
    n_gen = len(gen_id_list)
    last_id = gen_id_list[-1] if gen_id_list else None
    last_tok = tokenizer.convert_ids_to_tokens(last_id) if last_id is not None else None
    raw = _strip_generation_artifacts(
        tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    )
    parse_ok, _obj = extract_json_object(raw)
    pred = (
        _extract_prediction(raw, known, prompt_version=PROMPT_VERSION_CHAT_JSON_V3)
        if raw
        else "Sem sugestao"
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "latency_ms": float(latency_ms),
        "prompt_tokens": input_len,
        "generated_tokens": n_gen,
        "generated_token_ids": gen_id_list,
        "stop_token_id": last_id,
        "stop_token": last_tok,
        "reached_max_new_tokens": bool(n_gen >= MAX_NEW),
        "raw_output": raw,
        "y_pred": pred,
        "parse_success": bool(parse_ok),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    test_df = pd.read_csv(TEST_CSV, encoding="utf-8")
    vocab = json.loads(VOCAB_JSON.read_text(encoding="utf-8"))
    known = set(vocab)
    sample = select_cases(test_df, args.n, args.seed)
    sample_path = out_dir / "sample_50_case_ids.csv"
    sample[["case_id", "specialty_label", "holdout_row"]].to_csv(
        sample_path, index=False, encoding="utf-8"
    )

    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    print(f"[gemma-eos] loading {cfg['base_model']} + adapter", flush=True)
    t_load = time.perf_counter()
    from peft import PeftModel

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
    print(f"[gemma-eos] loaded in {load_s:.1f}s device={device}", flush=True)

    audit = audit_tokenizer(tokenizer)
    audit["experiment"] = "diagnostic_eos_validation"
    audit["not_a_replacement_for_historical_results"] = True
    _write_json(out_dir / "tokenizer_audit.json", audit)

    eos_orig = _eos_token_ids_for_generate(tokenizer)
    eos_corr = corrected_eos_ids(tokenizer)
    print(f"[gemma-eos] ORIGINAL eos_token_id={eos_orig}", flush=True)
    print(f"[gemma-eos] CORRECTED eos_token_id={eos_corr}", flush=True)
    if 107 not in _as_id_list(eos_corr) and audit["end_of_turn_id"] not in _as_id_list(
        eos_corr
    ):
        raise SystemExit("Abort: <end_of_turn> was not added to corrected EOS list.")

    n_warm = min(int(args.warmup), len(sample))
    print(f"[gemma-eos] warmup {n_warm} (original EOS; not scored)", flush=True)
    for i in range(n_warm):
        generate_one(
            model=model,
            tokenizer=tokenizer,
            device=device,
            text=str(sample.iloc[i]["primary_text"]),
            specialty_list=vocab,
            known=known,
            eos_ids=eos_orig,
        )

    rows: list[dict[str, Any]] = []
    for i, rec in sample.iterrows():
        text = str(rec["primary_text"])
        gold = str(rec["specialty_label"])
        a = generate_one(
            model=model,
            tokenizer=tokenizer,
            device=device,
            text=text,
            specialty_list=vocab,
            known=known,
            eos_ids=eos_orig,
        )
        b = generate_one(
            model=model,
            tokenizer=tokenizer,
            device=device,
            text=text,
            specialty_list=vocab,
            known=known,
            eos_ids=eos_corr,
        )
        row = {
            "case_index_in_sample": int(i),
            "holdout_row": int(rec["holdout_row"]),
            "case_id": str(rec["case_id"]),
            "y_true": gold,
            "prediction_original": a["y_pred"],
            "prediction_corrected": b["y_pred"],
            "predictions_equal": a["y_pred"] == b["y_pred"],
            "raw_output_original": a["raw_output"],
            "raw_output_corrected": b["raw_output"],
            "generated_tokens_original": a["generated_tokens"],
            "generated_tokens_corrected": b["generated_tokens"],
            "latency_ms_original": a["latency_ms"],
            "latency_ms_corrected": b["latency_ms"],
            "parse_success_original": a["parse_success"],
            "parse_success_corrected": b["parse_success"],
            "reached_max_new_tokens_original": a["reached_max_new_tokens"],
            "reached_max_new_tokens_corrected": b["reached_max_new_tokens"],
            "prompt_tokens_original": a["prompt_tokens"],
            "prompt_tokens_corrected": b["prompt_tokens"],
            "stop_token_id_original": a["stop_token_id"],
            "stop_token_original": a["stop_token"],
            "stop_token_id_corrected": b["stop_token_id"],
            "stop_token_corrected": b["stop_token"],
            "generated_token_ids_original": json.dumps(a["generated_token_ids"]),
            "generated_token_ids_corrected": json.dumps(b["generated_token_ids"]),
        }
        rows.append(row)
        if (int(i) + 1) % 5 == 0 or int(i) == 0:
            print(
                f"[gemma-eos] {int(i)+1}/{len(sample)} "
                f"tok A={a['generated_tokens']} B={b['generated_tokens']} "
                f"latA={a['latency_ms']:.0f} latB={b['latency_ms']:.0f} "
                f"eq={row['predictions_equal']}",
                flush=True,
            )

    paired = pd.DataFrame(rows)
    paired.to_csv(out_dir / "paired_smoke_50.csv", index=False, encoding="utf-8")

    n_eq = int(paired["predictions_equal"].sum())
    n_diff = int((~paired["predictions_equal"]).sum())
    divergences = paired.loc[~paired["predictions_equal"]].copy()
    divergences.to_csv(out_dir / "prediction_divergences.csv", index=False, encoding="utf-8")

    def arm(prefix: str, tok_col: str, lat_col: str, parse_col: str, pred_col: str, max_col: str):
        tok = paired[tok_col].astype(float).tolist()
        lat = paired[lat_col].astype(float).tolist()
        st = _stats(tok)
        sl = _stats(lat)
        return {
            "generated_tokens_mean": st["mean"],
            "generated_tokens_p50": st["p50"],
            "generated_tokens_p95": st["p95"],
            "pct_reached_max_new_tokens": float(100.0 * paired[max_col].mean()),
            "n_reached_max_new_tokens": int(paired[max_col].sum()),
            "latency_mean_ms": sl["mean"],
            "latency_p50_ms": sl["p50"],
            "latency_p95_ms": sl["p95"],
            "throughput_cases_per_s": sl["throughput_cases_per_s"],
            "parse_success": float(paired[parse_col].mean()),
            "n_sem_sugestao": int((paired[pred_col].astype(str) == "Sem sugestao").sum()),
        }

    original = arm(
        "original",
        "generated_tokens_original",
        "latency_ms_original",
        "parse_success_original",
        "prediction_original",
        "reached_max_new_tokens_original",
    )
    corrected = arm(
        "corrected",
        "generated_tokens_corrected",
        "latency_ms_corrected",
        "parse_success_corrected",
        "prediction_corrected",
        "reached_max_new_tokens_corrected",
    )

    stop_corr_vc = paired["stop_token_corrected"].value_counts().to_dict()
    summary = {
        "experiment": "diagnostic_eos_validation",
        "label": "diagnostic / EOS validation — NOT a replacement for historical results",
        "does_not_overwrite": [
            "specialty_latency_final_20260818",
            "canonical adapters",
            "train_lora_hf.py EOS helper",
        ],
        "n": int(len(paired)),
        "warmup": n_warm,
        "warmup_excluded_from_stats": True,
        "selection": {
            "method": "stratified_by_specialty_label",
            "seed": args.seed,
            "source": str(TEST_CSV),
            "order": "ascending holdout_row after sampling",
        },
        "load_time_s": load_s,
        "device": device,
        "max_new_tokens": MAX_NEW,
        "eos_original": _as_id_list(eos_orig),
        "eos_corrected": _as_id_list(eos_corr),
        "only_difference": "eos_token_id passed to model.generate",
        "original": original,
        "corrected": corrected,
        "predictions_equal": n_eq,
        "predictions_different": n_diff,
        "agreement_pct": float(100.0 * n_eq / max(1, len(paired))),
        "stop_token_corrected_value_counts": {str(k): int(v) for k, v in stop_corr_vc.items()},
        "finished_at": _now(),
    }
    _write_json(out_dir / "summary.json", summary)

    print(json.dumps(
        {
            "n": summary["n"],
            "agreement_pct": summary["agreement_pct"],
            "tokens_p50_orig": original["generated_tokens_p50"],
            "tokens_p50_corr": corrected["generated_tokens_p50"],
            "lat_p50_orig": original["latency_p50_ms"],
            "lat_p50_corr": corrected["latency_p50_ms"],
            "out_dir": str(out_dir),
        },
        indent=2,
    ), flush=True)


if __name__ == "__main__":
    main()

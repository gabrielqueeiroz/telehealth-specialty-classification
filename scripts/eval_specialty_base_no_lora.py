"""
Avaliacao base (sem LoRA) — mesmo protocolo da suite QLoRA de especialidade.

Reutiliza configs em configs/lora/specialty_random_holdout/*.json:
- coorte random holdout (cohort_test.csv)
- prompt specialty_chat_json_v3
- vocabulário 14 classes elegiveis

Uso:
  python scripts/eval_specialty_base_no_lora.py --config configs/lora/specialty_random_holdout/qwen2.5_3b.json
  python scripts/eval_specialty_base_no_lora.py --config configs/lora/specialty_random_holdout/phi3.5_mini.json --max-eval-samples 40
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from teleconsultations.train_lora_hf import (  # noqa: E402
    _evaluate_generation,
    _load_json,
    _load_model_tokenizer,
    _load_specialty_vocab,
    _load_train_test_dataframes,
    _prompt_version_from_config,
    _write_json,
)

DEFAULT_OUT = REPO / "teleconsultations/processed/experiments/specialty_base_random_holdout"


def _base_experiment_id(lora_exp_id: str) -> str:
    if lora_exp_id.endswith("_lora"):
        return lora_exp_id[: -len("_lora")] + "_base"
    return f"{lora_exp_id}_base_no_lora"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    cfg = _load_json(args.config)
    lora_exp_id = str(cfg.get("experiment_id", args.config.stem))
    exp_id = _base_experiment_id(lora_exp_id)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ev_cfg = cfg.get("evaluation", {})
    tr_cfg = cfg.get("training", {})
    crit = list(ev_cfg.get("critical_classes", []))
    prompt_version = _prompt_version_from_config(cfg)

    _, test_df = _load_train_test_dataframes(cfg)
    specialty_list = _load_specialty_vocab(cfg, test_df)
    if args.max_eval_samples:
        test_df = test_df.head(int(args.max_eval_samples))

    started = datetime.now(timezone.utc).isoformat()
    model, tokenizer, device = _load_model_tokenizer(
        base_model=str(cfg["base_model"]),
        training_cfg=tr_cfg,
        device_pref=args.device,
    )
    model.eval()

    print(
        f"[eval-base] {exp_id} n={len(test_df)} device={device} prompt={prompt_version}",
        flush=True,
    )
    eval_res = _evaluate_generation(
        model=model,
        tokenizer=tokenizer,
        eval_df=test_df,
        critical_classes=crit,
        device=device,
        max_samples=None,
        specialty_list=specialty_list,
        prompt_version=prompt_version,
        max_input_tokens=int(tr_cfg.get("max_seq_length", 1024)),
    )
    finished = datetime.now(timezone.utc).isoformat()

    metrics = dict(eval_res.metrics)
    metrics.update(
        {
            "mode": "eval_base_no_lora",
            "experiment_id": exp_id,
            "paired_lora_experiment_id": lora_exp_id,
            "base_model": str(cfg["base_model"]),
            "lora_enabled": False,
            "prompt_version": prompt_version,
            "validation_mode": ev_cfg.get("validation_mode", "random_holdout"),
            "cohort_split_id": cfg.get("dataset", {}).get("cohort_split_id"),
            "n_classes_eval": len(specialty_list),
            "config_path": str(args.config),
            "started_at": started,
            "finished_at": finished,
        }
    )

    metrics_path = out_dir / f"{exp_id}_metrics.json"
    pred_path = out_dir / f"{exp_id}_predictions.csv"
    meta_path = out_dir / f"{exp_id}_eval_meta.json"
    _write_json(metrics_path, metrics)
    eval_res.predictions_df.to_csv(pred_path, index=False, encoding="utf-8")
    _write_json(
        meta_path,
        {
            "experiment_id": exp_id,
            "paired_lora_experiment_id": lora_exp_id,
            "metrics_path": str(metrics_path),
            "predictions_path": str(pred_path),
        },
    )

    print(
        json.dumps(
            {
                "status": "completed",
                "experiment_id": exp_id,
                "accuracy": metrics.get("accuracy"),
                "macro_f1": metrics.get("macro_f1"),
                "metrics_path": str(metrics_path),
                "predictions_path": str(pred_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

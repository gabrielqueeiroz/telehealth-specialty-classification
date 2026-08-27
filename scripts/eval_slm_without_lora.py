from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from teleconsultations.dataset import build_classification_table, load_internal
from teleconsultations.train_lora_hf import (
    _evaluate_generation,
    _load_model_tokenizer,
    _load_json,
    _temporal_split,
)


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--suffix", type=str, default="base_no_lora")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    args = parser.parse_args()

    cfg = _load_json(args.config)
    exp_id = str(cfg.get("experiment_id", args.config.stem))
    out_root = Path(str(cfg.get("artifacts", {}).get("output_dir", "teleconsultations/processed/experiments/v2_latest_slm_lora")))
    out_root.mkdir(parents=True, exist_ok=True)

    ev_cfg = dict(cfg.get("evaluation", {}))
    tr_cfg = dict(cfg.get("training", {}))
    crit = list(ev_cfg.get("critical_classes", []))
    test_size = float(ev_cfg.get("test_size", 0.2))

    df = build_classification_table(
        load_internal(),
        target_mode="single",
        status="completed",
        min_label_count=5,
        with_code_dict=True,
        include_cid10=False,
    )
    _, test_df = _temporal_split(df, test_size=test_size)

    model, tokenizer, device = _load_model_tokenizer(
        base_model=str(cfg["base_model"]),
        training_cfg=tr_cfg,
        device_pref=args.device,
    )
    model.eval()

    eval_res = _evaluate_generation(
        model=model,
        tokenizer=tokenizer,
        eval_df=test_df,
        critical_classes=crit,
        device=device,
        max_samples=None,
    )
    metrics = dict(eval_res.metrics)
    metrics["mode"] = "eval_only_base_no_lora"
    metrics["experiment_id"] = exp_id
    metrics["base_model"] = str(cfg["base_model"])
    metrics["lora_enabled"] = False
    metrics["config_path"] = str(args.config)

    tag = f"{exp_id}_{args.suffix}"
    metrics_path = out_root / f"{tag}_metrics.json"
    pred_path = out_root / f"{tag}_predictions.csv"
    _write_json(metrics_path, metrics)
    eval_res.predictions_df.to_csv(pred_path, index=False, encoding="utf-8")

    print(
        json.dumps(
            {
                "status": "completed",
                "experiment_id": exp_id,
                "metrics_path": str(metrics_path),
                "predictions_path": str(pred_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

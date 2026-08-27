"""Consolidate SLM specialty benchmark runs (phase 1 and/or phase 2) into CSV."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "teleconsultations/processed/experiments/slm_benchmark_specialty"

PHASE_CONFIG = {
    "phase1_screening": {
        "runs_dir": BENCH / "runs/phase1_screening",
        "out_csv": BENCH / "phase1_aggregate_all_models.csv",
        "model_order": [
            "qwen2.5_7b_q4",
            "mistral_7b_q4",
            "gemma2_2b_q4",
            "phi3.5_mini_q4",
            "qwen2.5_3b_q4",
            "llama3.2_3b_q4",
            "tinyllama_1.1b_q4",
        ],
    },
    "phase2_deep_dive": {
        "runs_dir": BENCH / "runs/phase2_deep_dive",
        "out_csv": BENCH / "phase2_aggregate_all_models.csv",
        "model_order": [
            "qwen2.5_7b_q4",
            "gemma2_2b_q4",
            "phi3.5_mini_q4",
            "qwen2.5_3b_q4",
        ],
    },
}


def consolidate_phase(phase: str) -> pd.DataFrame:
    cfg = PHASE_CONFIG[phase]
    rows: list[dict] = []
    for d in sorted(cfg["runs_dir"].iterdir()):
        if not d.is_dir() or d.name.startswith("smoke") or d.name.startswith("_"):
            continue
        agg = d / "aggregate_summary.csv"
        if not agg.exists():
            continue
        created = None
        meta_path = d / "benchmark_meta.json"
        if meta_path.exists():
            created = json.loads(meta_path.read_text(encoding="utf-8")).get("created_at_utc")
        for _, r in pd.read_csv(agg).iterrows():
            rows.append({**r.to_dict(), "run_id": d.name, "created_at_utc": created})

    if not rows:
        raise FileNotFoundError(f"No aggregate_summary.csv found under {cfg['runs_dir']}")

    df = pd.DataFrame(rows)
    df = df.sort_values("created_at_utc").groupby("model_id", as_index=False).tail(1)
    df["model_name"] = df["display_name"].str.replace(r" Q4_K_M$", "", regex=True)
    order = [m for m in cfg["model_order"] if m in df["model_id"].values]
    extra = [m for m in df["model_id"] if m not in order]
    df = df.set_index("model_id").reindex(order + extra).reset_index()
    cfg["out_csv"].parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg["out_csv"], index=False, encoding="utf-8-sig")
    print(f"[{phase}] Wrote {len(df)} models to {cfg['out_csv']}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Export consolidated SLM benchmark CSVs")
    parser.add_argument(
        "--phase",
        choices=["phase1_screening", "phase2_deep_dive", "all"],
        default="all",
        help="Which phase to export (default: all)",
    )
    args = parser.parse_args()
    phases = list(PHASE_CONFIG) if args.phase == "all" else [args.phase]
    for phase in phases:
        consolidate_phase(phase)


if __name__ == "__main__":
    main()

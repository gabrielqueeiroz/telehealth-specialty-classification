"""Auditoria somente-leitura: médias F1, wins, P/R (não altera dissertação)."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
EXP = REPO / "teleconsultations" / "processed" / "experiments"
OUT = REPO / "scripts" / "analysis" / "output"

wide = pd.read_csv(EXP / "specialty_pipelines" / "f1_by_specialty_wide.csv")
rf = pd.read_csv(EXP / "specialty_rf_random_holdout" / "tfidf_rf_final" / "per_class.csv")
heat = pd.read_csv(
    EXP / "specialty_pipelines" / "figures" / "fig_f1_especialidade_heatmap_values.csv",
    index_col=0,
)

order = list(wide["specialty"])
slm_cols = [
    "Qwen2.5-7B baseline",
    "Qwen2.5-3B + QLoRA",
    "Gemma-2-2B + QLoRA",
    "Phi-3.5-mini + QLoRA",
]
rf_map = dict(zip(rf["specialty"], rf["f1"]))
sup_map = dict(zip(rf["specialty"], rf["support"]))

print("=== MEANS (RF final) ===")
means = []
for s in order:
    vals = [float(wide.loc[wide.specialty == s, c].iloc[0]) for c in slm_cols]
    vals.append(float(rf_map[s]))
    mean = sum(vals) / 5
    means.append((s, int(sup_map[s]), mean, vals))

for s, sup, mean, _ in sorted(means, key=lambda x: -x[2]):
    print(f"{s}|{sup}|{mean:.12f}|round3={round(mean, 3):.3f}")

print("\n=== DISSERTATION CLAIMS ===")
claims = {
    "Oftalmologia": 0.907,
    "Dermatologia": 0.876,
    "Ortopedia e Traumatologia": 0.771,
    "Pediatria": 0.392,
    "Gastroenterologia": 0.371,
}
for s, claimed in claims.items():
    mean = next(m for n, _, m, _ in means if n == s)
    status = "CONFIRMADO" if round(mean, 3) == claimed else "CORRIGIR"
    print(f"{s}: claimed={claimed} actual_round3={round(mean, 3)} full={mean:.12f} -> {status}")

print("\n=== HISTORICAL wide f1_mean (RF histórico) ===")
for _, r in wide.iterrows():
    print(f"{r['specialty']}|{r['f1_mean_across_pipelines']:.12f}|round3={round(r['f1_mean_across_pipelines'], 3):.3f}")

print("\n=== WINNERS (RF final heatmap) ===")
exclusive: Counter[str] = Counter()
ties = []
for s in heat.index:
    row = heat.loc[s]
    mx = float(row.max())
    winners = list(row[row == mx].index)
    # float equality: use tolerance
    winners = [c for c in row.index if abs(float(row[c]) - mx) < 1e-12]
    if len(winners) == 1:
        exclusive[winners[0]] += 1
        print(f"{s}|{winners[0]}|{mx:.10f}|empate=no")
    else:
        ties.append((s, winners, mx))
        print(f"{s}|TIE:{'|'.join(winners)}|{mx:.10f}|empate=yes")

print("exclusive_wins", dict(exclusive))
print("ties", ties)
share: Counter[str] = Counter()
for s in heat.index:
    row = heat.loc[s]
    mx = float(row.max())
    for w in row.index:
        if abs(float(row[w]) - mx) < 1e-12:
            share[w] += 1
print("including_ties_as_shared", dict(share))

# Precision/Recall Cardiologia + Gastroenterologia
print("\n=== P/R CARDIO + GASTRO ===")
files = {
    "Qwen2.5-7B base": EXP / "specialty_pipelines" / "per_class_qwen25_7b.csv",
    "Qwen2.5-3B + QLoRA": EXP / "specialty_pipelines" / "per_class_qwen25_3b_qlora.csv",
    "Gemma-2-2B + QLoRA": EXP / "specialty_pipelines" / "per_class_gemma2_2b_qlora.csv",
    "Phi-3.5-mini + QLoRA": EXP / "specialty_pipelines" / "per_class_phi35_mini_qlora.csv",
    "TF-IDF + RF final": EXP / "specialty_rf_random_holdout" / "tfidf_rf_final" / "per_class.csv",
}
for label, path in files.items():
    df = pd.read_csv(path)
    f1col = "f1" if "f1" in df.columns else "f1_score"
    for spec in ["Cardiologia", "Gastroenterologia"]:
        r = df.loc[df["specialty"] == spec].iloc[0]
        print(
            f"{label}|{spec}|P={float(r['precision']):.12f}|R={float(r['recall']):.12f}|"
            f"F1={float(r[f1col]):.12f}|file={path.name}"
        )

# Support n<20
print("\n=== SUPPORT ===")
for s in sorted(sup_map, key=lambda k: sup_map[k]):
    flag = " <20" if sup_map[s] < 20 else ""
    print(f"{s}|{int(sup_map[s])}{flag}")

# Pediatria F1 range
print("\n=== PEDIATRIA F1s ===")
for s, sup, mean, vals in means:
    if s == "Pediatria":
        labels = slm_cols + ["RF final"]
        for lab, v in zip(labels, vals):
            print(lab, v)
        print("max", max(vals), "min", min(vals))

# Cirurgia Geral winner
print("\n=== CIRURGIA GERAL ===")
print(heat.loc["Cirurgia Geral"])

# Write consolidated heatmap CSV to analysis/output (canonical copy)
OUT.mkdir(parents=True, exist_ok=True)
# Column order requested by user
out_heat = heat[
    [
        "TF-IDF + Random Forest",
        "Qwen2.5-7B base",
        "Qwen2.5-3B + QLoRA",
        "Gemma-2-2B + QLoRA",
        "Phi-3.5-mini + QLoRA",
    ]
].copy()
out_heat.index.name = "specialty"
out_heat.to_csv(OUT / "f1_by_specialty_heatmap_canonical.csv", encoding="utf-8")

# means table
mean_df = pd.DataFrame(
    [{"specialty": s, "support": sup, "f1_mean": mean} for s, sup, mean, _ in means]
).sort_values("f1_mean", ascending=False)
mean_df.to_csv(OUT / "f1_mean_by_specialty_rf_final.csv", index=False, encoding="utf-8")
print("\nWrote", OUT / "f1_by_specialty_heatmap_canonical.csv")
print("Wrote", OUT / "f1_mean_by_specialty_rf_final.csv")

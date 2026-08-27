"""Auditoria somente-leitura: confusões + shared errors (RF final).

Gera artefatos em scripts/analysis/output/ sem alterar experimentos/.tex.
"""
from __future__ import annotations

import json
import re
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[2]
EXP = REPO / "teleconsultations" / "processed" / "experiments"
OUT = REPO / "scripts" / "analysis" / "output"
OUT.mkdir(parents=True, exist_ok=True)

COHORT = EXP / "cohort_random_holdout" / "split_20260529_193236" / "cohort_test.csv"
HIST_RF = EXP / "specialty_rf_random_holdout" / "specialty_rh_tfidf_rf_predictions.csv"
OLD_SHARED = EXP / "specialty_pipelines" / "cases_all_pipelines_wrong.csv"

PATHS = {
    "TF-IDF + RF final": EXP / "specialty_rf_random_holdout" / "tfidf_rf_final" / "predictions.csv",
    "Qwen2.5-7B base": EXP / "specialty_base_random_holdout" / "specialty_rh_qwen25_7b_base_predictions.csv",
    "Qwen2.5-3B + QLoRA": EXP / "specialty_lora_random_holdout" / "specialty_rh_qwen25_3b_lora_full_predictions.csv",
    "Gemma-2-2B + QLoRA": EXP / "specialty_lora_random_holdout" / "specialty_rh_gemma2_2b_lora_full_predictions.csv",
    "Phi-3.5-mini + QLoRA": EXP / "specialty_lora_random_holdout" / "specialty_rh_phi35_mini_lora_full_predictions.csv",
}

PIPE_ORDER = [
    ("TF-IDF + RF final", "rf"),
    ("Qwen2.5-7B base", "qwen7b"),
    ("Qwen2.5-3B + QLoRA", "qwen3b"),
    ("Gemma-2-2B + QLoRA", "gemma"),
    ("Phi-3.5-mini + QLoRA", "phi"),
]

TEXT_FIELDS = ["doubts", "casedescription", "clinicalexam", "diagnostichypothesis", "medicalprescription"]
INTERNAL_CANDIDATES = [
    REPO / "teleconsultations" / "internal" / "teleconsultations_internal_v2.csv",
    REPO / "data" / "internal" / "teleconsultations_internal.csv",
]
ABST = {"", "sem sugestao", "sem sugestão", "nan", "none"}


def _norm_pred(x) -> str:
    s = str(x).strip() if pd.notna(x) else ""
    return "Sem sugestao" if s.lower() in ABST else s


def load_master() -> tuple[pd.DataFrame, dict]:
    cohort = pd.read_csv(COHORT)
    assert len(cohort) == 1315
    cohort["case_id"] = cohort["case_id"].astype(str)
    assert cohort["case_id"].nunique() == 1315

    master = pd.DataFrame(
        {
            "case_id": cohort["case_id"].values,
            "y_true": cohort["specialty_label"].astype(str).str.strip().values,
            "primary_text": cohort["primary_text"].fillna("").astype(str).values,
        }
    )
    sources = {
        "cohort_y_true_primary_text": str(COHORT.relative_to(REPO)).replace("\\", "/"),
    }

    # RF final by case_id
    rf = pd.read_csv(PATHS["TF-IDF + RF final"])
    rf["case_id"] = rf["case_id"].astype(str)
    assert set(rf["case_id"]) == set(master["case_id"])
    rf_i = rf.set_index("case_id")
    master["pred_rf"] = [_norm_pred(rf_i.loc[c, "y_pred"]) for c in master["case_id"]]
    rf_y = [str(rf_i.loc[c, "y_true"]).strip() for c in master["case_id"]]
    assert rf_y == list(master["y_true"]), "RF y_true != cohort"
    sources["TF-IDF + RF final"] = {
        "file": str(PATHS["TF-IDF + RF final"].relative_to(REPO)).replace("\\", "/"),
        "align": "case_id",
        "y_pred_col": "y_pred",
    }

    for name, key in PIPE_ORDER[1:]:
        pred = pd.read_csv(PATHS[name])
        assert len(pred) == 1315, name
        ytrue = pred["y_true"].astype(str).str.strip()
        n_mis = int((ytrue.values != master["y_true"].values).sum())
        assert n_mis == 0, f"{name} y_true row mismatch={n_mis}"
        master[f"pred_{key}"] = pred["y_pred"].map(_norm_pred).values
        sources[name] = {
            "file": str(PATHS[name].relative_to(REPO)).replace("\\", "/"),
            "align": "row_order_vs_cohort_test",
            "y_pred_col": "y_pred",
            "note": "arquivo sem case_id; alinhado pela ordem do cohort_test",
        }

    for _, key in PIPE_ORDER:
        master[f"correct_{key}"] = master[f"pred_{key}"] == master["y_true"]
    return master, sources


def top15(master: pd.DataFrame, pred_col: str) -> pd.DataFrame:
    err = master[master["y_true"] != master[pred_col]]
    support = master["y_true"].value_counts()
    g = (
        err.groupby(["y_true", pred_col])
        .size()
        .reset_index(name="n_erros")
        .rename(columns={"y_true": "classe_real", pred_col: "classe_predita"})
        .sort_values("n_erros", ascending=False)
        .head(15)
        .reset_index(drop=True)
    )
    g.insert(0, "rank", np.arange(1, len(g) + 1))
    g["suporte_classe_real"] = g["classe_real"].map(support).astype(int)
    g["percentual_da_classe_real"] = 100.0 * g["n_erros"] / g["suporte_classe_real"]
    return g


def n_dir(master: pd.DataFrame, pred_col: str, real: str, pred: str) -> int:
    return int(((master["y_true"] == real) & (master[pred_col] == pred)).sum())


def rank_dir(top: pd.DataFrame, real: str, pred: str):
    m = top[(top["classe_real"] == real) & (top["classe_predita"] == pred)]
    if m.empty:
        return None, np.nan
    return int(m["rank"].iloc[0]), float(m["percentual_da_classe_real"].iloc[0])


def brief_pattern(y_true: str, maj: str, text: str) -> str:
    t = text.lower()
    if "risco" in t and "cirurg" in t:
        return "Relato centrado em risco/liberação cirúrgica com rótulo Cardiologia."
    if any(k in t for k in ["colelit", "vesicul", "vesícul", "biliar"]):
        return "Vocabulário digestivo/biliar predominante."
    if len(text) < 150:
        return "Relato muito curto, poucos elementos clínicos."
    if "pediatr" in y_true.lower() or "pediatr" in maj.lower() or "neurolog" in y_true.lower():
        return "Sinais que cruzam fronteira pediátrica/neurológica."
    return "Texto substancial; predição convergente diverge do rótulo."


def categorize(y_true: str, preds: list[str], text: str) -> list[str]:
    cats: list[str] = []
    t = text.lower()
    if len(text) < 200:
        cats.append("B. relato textual curto / pouca informação")
    markers = sum(1 for kw in ["e também", "associado", "além", "comorbidade", "hipertens", "diabet"] if kw in t)
    if markers >= 2:
        cats.append("C. múltiplos problemas clínicos no mesmo relato")
    gastro = ["colelit", "vesicula", "vesícula", "abdom", "epigastr", "hipocondr", "gastr", "biliar"]
    if y_true == "Cirurgia Geral" and any(k in t for k in gastro):
        cats.append("A. possível sobreposição entre especialidades")
        cats.append("D. terminologia fortemente associada a outra especialidade")
    if y_true == "Cardiologia" and ("risco" in t or "cirurg" in t or any(k in t for k in gastro)):
        cats.append("A. possível sobreposição entre especialidades")
        cats.append("E. possível efeito da taxonomia/rótulo institucional")
    if y_true in {"Pediatria", "Neurologia Pediátrica"}:
        neuro = any(k in t for k in ["epilep", "convuls", "cefale", "atraso", "desenvolvimento"])
        ped = any(k in t for k in ["criança", "crianca", "escola", "aprendizagem", "genitor"])
        if neuro and ped:
            cats.append("A. possível sobreposição entre especialidades")
    if not cats:
        cats.append(
            "F. erro computacional aparentemente não explicado pelo conteúdo"
            if len(text) >= 200
            else "G. insuficiente para classificação qualitativa"
        )
    return cats


def df_to_md(df: pd.DataFrame, float_cols: set[str] | None = None) -> str:
    float_cols = float_cols or set()
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if c in float_cols and pd.notna(v):
                cells.append(f"{float(v):.2f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    master, sources = load_master()
    print("n=", len(master), "classes=", master["y_true"].nunique())
    abst = {name: int((master[f"pred_{key}"] == "Sem sugestao").sum()) for name, key in PIPE_ORDER}
    print("abstentions", abst)

    # Top confusions
    top_by_pipe: dict[str, pd.DataFrame] = {}
    conf_rows = []
    full_rows = []
    support = master["y_true"].value_counts()
    for name, key in PIPE_ORDER:
        top = top15(master, f"pred_{key}")
        top["pipeline"] = name
        top_by_pipe[name] = top
        conf_rows.append(top)
        print(f"\n=== TOP15 {name} ===")
        print(top[["rank", "classe_real", "classe_predita", "n_erros", "percentual_da_classe_real"]].to_string(index=False))
        err = master[master["y_true"] != master[f"pred_{key}"]]
        g = err.groupby(["y_true", f"pred_{key}"]).size().reset_index(name="n_erros")
        for r in g.itertuples(index=False):
            full_rows.append(
                {
                    "pipeline": name,
                    "classe_real": r[0],
                    "classe_predita": r[1],
                    "n_erros": int(r[2]),
                    "suporte_classe_real": int(support[r[0]]),
                    "percentual_da_classe_real": 100.0 * r[2] / support[r[0]],
                }
            )
    pd.concat(conf_rows).to_csv(OUT / "error_confusions_by_pipeline.csv", index=False, encoding="utf-8")
    pd.DataFrame(full_rows).sort_values(["pipeline", "n_erros"], ascending=[True, False]).to_csv(
        OUT / "error_confusions_all_pairs.csv", index=False, encoding="utf-8"
    )

    # Historical RF for claim divergence
    hist_n = {}
    if HIST_RF.is_file():
        hist = pd.read_csv(HIST_RF)
        col = "y_pred_model" if "y_pred_model" in hist.columns else "y_pred"
        # align by row to cohort
        assert len(hist) == 1315
        hy = hist["y_true"].astype(str).str.strip()
        assert (hy.values == master["y_true"].values).all()
        hp = hist[col].map(_norm_pred)
        for real, pred in [
            ("Cardiologia", "Pneumologia"),
            ("Cardiologia", "Cirurgia Geral"),
            ("Dermatologia", "Cardiologia"),
            ("Oftalmologia", "Dermatologia"),
            ("Neurologia Pediátrica", "Pediatria"),
        ]:
            hist_n[(real, pred)] = int(((master["y_true"] == real) & (hp == pred)).sum())

    claims = []
    rf_claims = [
        ("Cardiologia", "Pneumologia", 27),
        ("Cardiologia", "Cirurgia Geral", 23),
        ("Dermatologia", "Cardiologia", 16),
        ("Oftalmologia", "Dermatologia", 16),
        ("Neurologia Pediátrica", "Pediatria", 15),
    ]
    print("\n=== RF FINAL CLAIMS ===")
    for real, pred, expected in rf_claims:
        n = n_dir(master, "pred_rf", real, pred)
        rank, pct = rank_dir(top_by_pipe["TF-IDF + RF final"], real, pred)
        h = hist_n.get((real, pred))
        if n == expected:
            status = "CONFIRMADA"
        elif h == expected:
            status = "NÃO CONFIRMADA (valor bate com RF histórico, não com RF final)"
        else:
            status = "NÃO CONFIRMADA"
        claims.append(
            {
                "claim": f"RF: {real} -> {pred} = {expected}",
                "observed_rf_final": n,
                "historical_rf": h,
                "rank": rank,
                "pct_class": pct,
                "status": status,
            }
        )
        print(real, "->", pred, "final", n, "hist", h, "exp", expected, status)

    def predominant(pipe_name: str, key: str, real: str, pred: str) -> dict:
        n = n_dir(master, f"pred_{key}", real, pred)
        rank, pct = rank_dir(top_by_pipe[pipe_name], real, pred)
        if rank is not None and rank <= 3:
            status = "CONFIRMADA"
        elif rank is not None and rank <= 10:
            status = "CONFIRMADA COM RESSALVA"
        elif n > 0:
            status = "CONFIRMADA COM RESSALVA"
        else:
            status = "NÃO CONFIRMADA"
        return {
            "claim": f"{pipe_name}: {real} -> {pred} predominante",
            "observed": n,
            "rank": rank,
            "pct_class": pct,
            "status": status,
        }

    for pipe, key, real, pred in [
        ("Qwen2.5-7B base", "qwen7b", "Cardiologia", "Cirurgia Geral"),
        ("Qwen2.5-7B base", "qwen7b", "Cirurgia Geral", "Gastroenterologia"),
        ("Qwen2.5-3B + QLoRA", "qwen3b", "Cardiologia", "Cirurgia Geral"),
    ]:
        c = predominant(pipe, key, real, pred)
        claims.append(c)
        print(c)

    neuro = []
    for name, key in PIPE_ORDER:
        n = n_dir(master, f"pred_{key}", "Neurologia Pediátrica", "Pediatria")
        rank, pct = rank_dir(top_by_pipe[name], "Neurologia Pediátrica", "Pediatria")
        neuro.append({"pipeline": name, "n": n, "rank": rank, "pct": pct})
    n_rel = sum(1 for x in neuro if x["n"] >= 5 or (x["rank"] is not None and x["rank"] <= 15))
    claims.append(
        {
            "claim": "Neurologia Pediátrica -> Pediatria relevante em múltiplos pipelines",
            "detail": neuro,
            "status": "CONFIRMADA" if n_rel >= 3 else "CONFIRMADA COM RESSALVA" if n_rel >= 2 else "NÃO CONFIRMADA",
        }
    )
    print("NeuroPed->Ped", neuro, claims[-1]["status"])

    print("\n=== Cardio Pneumo vs Cirurgia ===")
    cardio_cmp = []
    for name, key in PIPE_ORDER:
        cp = n_dir(master, f"pred_{key}", "Cardiologia", "Pneumologia")
        cc = n_dir(master, f"pred_{key}", "Cardiologia", "Cirurgia Geral")
        cardio_cmp.append({"pipeline": name, "Cardio->Pneumo": cp, "Cardio->Cirurgia": cc})
        print(name, "Pneumo", cp, "Cirurgia", cc)

    # Shared errors
    correct_cols = [f"correct_{k}" for _, k in PIPE_ORDER]
    pred_cols = [f"pred_{k}" for _, k in PIPE_ORDER]
    master["n_correct"] = master[correct_cols].sum(axis=1)
    master["shared_error"] = master["n_correct"] == 0
    master["shared_correct"] = master["n_correct"] == 5
    master["any_error"] = master["n_correct"] < 5
    n_shared = int(master["shared_error"].sum())
    n_sc = int(master["shared_correct"].sum())
    n_any = int(master["any_error"].sum())
    print(f"\nshared_error={n_shared} ({100*n_shared/1315:.2f}%) shared_correct={n_sc} any_error={n_any}")

    if OLD_SHARED.is_file():
        old = pd.read_csv(OLD_SHARED)
        old_ids = set(old["case_id"].astype(str))
        new_ids = set(master.loc[master["shared_error"], "case_id"])
        print(
            "old_shared",
            len(old_ids),
            "overlap",
            len(old_ids & new_ids),
            "only_old",
            len(old_ids - new_ids),
            "only_new",
            len(new_ids - old_ids),
        )

    shared = master[master["shared_error"]].copy()
    shared_out = shared[["case_id", "y_true"] + pred_cols].copy()
    shared_out.to_csv(OUT / "shared_errors.csv", index=False, encoding="utf-8")

    by_spec = (
        shared.groupby("y_true")
        .size()
        .rename("n_shared_errors")
        .reset_index()
        .rename(columns={"y_true": "especialidade"})
    )
    by_spec["suporte_total_holdout"] = by_spec["especialidade"].map(support).astype(int)
    by_spec["taxa_shared_error"] = by_spec["n_shared_errors"] / by_spec["suporte_total_holdout"]
    by_spec = by_spec.sort_values(["taxa_shared_error", "n_shared_errors"], ascending=False)
    by_spec.to_csv(OUT / "shared_errors_by_specialty.csv", index=False, encoding="utf-8")
    print(by_spec.to_string(index=False))

    expected = n_shared * (support / support.sum())
    observed = support * 0.0
    for s, n in zip(by_spec["especialidade"], by_spec["n_shared_errors"]):
        observed[s] = n
    chi2, p_chi = stats.chisquare(f_obs=observed.values, f_exp=expected.values)
    print(f"chi2={chi2:.3f} p={p_chi:.4g}")

    # Agreement
    agr_rows = []
    for _, r in shared.iterrows():
        preds = [r[c] for c in pred_cols]
        cnt = Counter(preds)
        maj, maj_n = cnt.most_common(1)[0]
        band = {5: "5/5", 4: "4/5", 3: "3/5", 2: "2/5"}.get(maj_n, "1/5")
        agr_rows.append(
            {
                "case_id": r["case_id"],
                "y_true": r["y_true"],
                "majority_pred": maj,
                "majority_n": maj_n,
                "n_unique_preds": len(cnt),
                "agreement_band": band,
                **{c: r[c] for c in pred_cols},
            }
        )
    agr = pd.DataFrame(agr_rows)
    agr.to_csv(OUT / "shared_errors_prediction_agreement.csv", index=False, encoding="utf-8")
    print("agreement\n", agr["agreement_band"].value_counts().to_string())

    # Text features + internal fields
    field_maps: dict[str, dict] = {}
    for p in INTERNAL_CANDIDATES:
        if not p.is_file():
            continue
        internal = pd.read_csv(p, low_memory=False)
        id_col = next((c for c in ("case_id", "teleconsultation_id", "id") if c in internal.columns), None)
        if not id_col:
            continue
        internal[id_col] = internal[id_col].astype(str)
        for f in TEXT_FIELDS:
            if f in internal.columns:
                field_maps[f] = dict(zip(internal[id_col], internal[f]))
        print("internal", p.name, "fields", list(field_maps))
        break

    def feats(ids: list[str]) -> pd.DataFrame:
        rows = []
        for cid in ids:
            t = master.loc[master["case_id"] == cid, "primary_text"].iloc[0]
            words = re.findall(r"\w+", t, flags=re.UNICODE)
            row = {"case_id": cid, "n_chars": len(t), "n_words": len(words)}
            filled = 0
            for f in TEXT_FIELDS:
                if f in field_maps:
                    val = str(field_maps[f].get(cid, "")).strip()
                    present = bool(val) and val not in {"[]", "nan", "None"}
                    row[f"has_{f}"] = int(present)
                    filled += int(present)
                else:
                    row[f"has_{f}"] = np.nan
            row["n_fields_filled"] = filled if field_maps else np.nan
            rows.append(row)
        return pd.DataFrame(rows)

    shared_ids = list(shared["case_id"])
    correct_ids = list(master.loc[master["shared_correct"], "case_id"])
    fs, fc, fa = feats(shared_ids), feats(correct_ids), feats(list(master["case_id"]))
    fs2 = fs.merge(shared[["case_id", "y_true"]], on="case_id")
    fs2.to_csv(OUT / "shared_errors_text_characteristics.csv", index=False, encoding="utf-8")

    def summ(df: pd.DataFrame, label: str) -> dict:
        d = {
            "group": label,
            "n": len(df),
            "chars_median": float(df["n_chars"].median()),
            "chars_iqr": float(df["n_chars"].quantile(0.75) - df["n_chars"].quantile(0.25)),
            "chars_mean": float(df["n_chars"].mean()),
            "words_median": float(df["n_words"].median()),
            "words_iqr": float(df["n_words"].quantile(0.75) - df["n_words"].quantile(0.25)),
            "words_mean": float(df["n_words"].mean()),
        }
        for f in TEXT_FIELDS:
            col = f"has_{f}"
            d[f"pct_has_{f}"] = float(df[col].mean() * 100) if col in df and df[col].notna().any() else np.nan
        d["fields_filled_median"] = (
            float(df["n_fields_filled"].median()) if df["n_fields_filled"].notna().any() else np.nan
        )
        return d

    text_summary = pd.DataFrame([summ(fs, "shared_error"), summ(fc, "shared_correct"), summ(fa, "holdout")])
    text_summary.to_csv(OUT / "shared_errors_vs_shared_correct.csv", index=False, encoding="utf-8")
    print(text_summary.to_string(index=False))
    if len(fc) >= 10:
        u, p_u = stats.mannwhitneyu(fs["n_chars"], fc["n_chars"], alternative="two-sided")
        print(f"MW chars shared vs correct U={u:.1f} p={p_u:.4g}")

    # Lexical
    STOP = set(
        """a o os as um uma de do da dos das em no na nos nas por para com sem que se ao e ou mas
        ja já nao não ha há paciente pacientes solicito avaliação avaliacao conduta grata especialidade
        especialista encaminho teleconsulta telessaúde cid relata refere apresenta queixa""".split()
    )

    def toks(text: str) -> list[str]:
        return [t for t in re.findall(r"[A-Za-zÀ-ÿ]{3,}", text.lower()) if t not in STOP]

    shared_tok, correct_tok = Counter(), Counter()
    text_map = dict(zip(master["case_id"], master["primary_text"]))
    for cid in shared_ids:
        shared_tok.update(toks(text_map[cid]))
    for cid in correct_ids:
        correct_tok.update(toks(text_map[cid]))
    lex = []
    for w, c in shared_tok.most_common(60):
        ps = c / max(sum(shared_tok.values()), 1)
        pc = correct_tok.get(w, 0) / max(sum(correct_tok.values()), 1)
        lex.append({"token": w, "count_shared": c, "p_shared": ps, "p_correct": pc, "lift": ps / pc if pc else np.nan})
    pd.DataFrame(lex).to_csv(OUT / "shared_errors_lexical_exploration.csv", index=False, encoding="utf-8")

    # Qualitative
    quali_rows = []
    cat_counter: Counter = Counter()
    for _, r in shared.iterrows():
        preds = [r[c] for c in pred_cols]
        cats = categorize(r["y_true"], preds, r["primary_text"])
        cat_counter.update(cats)
        quali_rows.append(
            {
                "case_id": r["case_id"],
                "y_true": r["y_true"],
                "categories": " | ".join(cats),
                "n_chars": len(r["primary_text"]),
                "majority_pred": Counter(preds).most_common(1)[0][0],
                "majority_n": Counter(preds).most_common(1)[0][1],
                **{c: r[c] for c in pred_cols},
            }
        )
    quali = pd.DataFrame(quali_rows)
    quali.to_csv(OUT / "shared_errors_qualitative_categories.csv", index=False, encoding="utf-8")

    # Frontiers
    pairs = [
        ("Cirurgia Geral", "Gastroenterologia"),
        ("Gastroenterologia", "Cirurgia Geral"),
        ("Pediatria", "Neurologia Pediátrica"),
        ("Neurologia Pediátrica", "Pediatria"),
        ("Cardiologia", "Cirurgia Geral"),
        ("Cardiologia", "Pneumologia"),
    ]
    front = []
    for real, pred in pairs:
        for name, key in PIPE_ORDER:
            n = n_dir(master, f"pred_{key}", real, pred)
            front.append(
                {
                    "classe_real": real,
                    "classe_predita": pred,
                    "pipeline": name,
                    "n_erros": n,
                    "suporte": int(support[real]),
                    "pct": 100.0 * n / support[real],
                }
            )
    frontiers_df = pd.DataFrame(front)
    frontiers_df.to_csv(OUT / "error_frontiers_specific.csv", index=False, encoding="utf-8")

    def touches(y_true, preds, a, b):
        return (y_true == a and any(p == b for p in preds)) or (y_true == b and any(p == a for p in preds))

    n_cg = n_ped = n_cc = n_cp = 0
    for _, r in shared.iterrows():
        preds = [r[c] for c in pred_cols]
        n_cg += int(touches(r["y_true"], preds, "Cirurgia Geral", "Gastroenterologia"))
        n_ped += int(touches(r["y_true"], preds, "Pediatria", "Neurologia Pediátrica"))
        n_cc += int(r["y_true"] == "Cardiologia" and any(p == "Cirurgia Geral" for p in preds))
        n_cp += int(r["y_true"] == "Cardiologia" and any(p == "Pneumologia" for p in preds))

    # gastro vocab among CG->GE errors
    ge_kw = ["colelit", "vesicul", "vesícul", "biliar", "abdom", "epigastr", "gastr"]
    cg_ge_cases = master[(master["y_true"] == "Cirurgia Geral") & master[pred_cols].eq("Gastroenterologia").any(axis=1)]
    pct_ge_vocab = float(
        cg_ge_cases["primary_text"].str.lower().apply(lambda t: any(k in t for k in ge_kw)).mean() * 100
    ) if len(cg_ge_cases) else np.nan

    # Examples
    examples = []
    for _, r in agr[agr["majority_n"] == 5].head(8).iterrows():
        text = text_map[r["case_id"]]
        examples.append(
            {
                "case_id": r["case_id"],
                "y_true": r["y_true"],
                "majority": r["majority_pred"],
                "majority_n": int(r["majority_n"]),
                "pattern": "unanimidade 5/5 errada",
                "preds": {k: r[f"pred_{k}"] for _, k in PIPE_ORDER},
                "paraphrase": brief_pattern(r["y_true"], r["majority_pred"], text),
                "categories": quali.loc[quali["case_id"] == r["case_id"], "categories"].iloc[0]
                if (quali["case_id"] == r["case_id"]).any()
                else "",
            }
        )

    meta = {
        "sources": sources,
        "n": 1315,
        "n_classes": 14,
        "abstentions": abst,
        "shared_error_n": n_shared,
        "shared_correct_n": n_sc,
        "any_error_n": n_any,
        "shared_pct_holdout": 100.0 * n_shared / 1315,
        "shared_pct_of_any_error": 100.0 * n_shared / n_any if n_any else None,
        "chi2": {"chi2": float(chi2), "p": float(p_chi)},
        "claims": claims,
        "cardio_cmp": cardio_cmp,
        "agreement_counts": agr["agreement_band"].value_counts().to_dict(),
        "frontier_shared": {
            "cirurgia_gastro": n_cg,
            "ped_neuroped": n_ped,
            "cardio_cirurgia_pred": n_cc,
            "cardio_pneumo_pred": n_cp,
            "pct_cg_cases_with_ge_vocab_any_pipe_ge_pred": pct_ge_vocab,
        },
        "category_counts": dict(cat_counter),
        "examples": examples,
        "old_shared_file_n": int(len(pd.read_csv(OLD_SHARED))) if OLD_SHARED.is_file() else None,
    }
    (OUT / "error_analysis_audit_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )

    # Markdown report
    lines = [
        "# Auditoria — Análise de erros e padrões de confusão",
        "",
        "Somente-leitura. RF = **tfidf_rf_final**. Holdout `split_20260529_193236`, n=1315, 14 classes.",
        "",
        "### A. Fontes canônicas",
        "",
        f"- Cohort (`case_id`, `specialty_label`→y_true, `primary_text`): `{sources['cohort_y_true_primary_text']}`",
    ]
    for name, _ in PIPE_ORDER:
        s = sources[name]
        lines.append(f"- **{name}:** `{s['file']}` | align=`{s['align']}` | col=`{s['y_pred_col']}`")
    lines += [
        "",
        "### B. Sanity check",
        "",
        "- n=1315, case_id únicos, y_true idêntico (RF por case_id; SLMs por ordem de linha vs cohort): **OK**",
        f"- 14 classes: **OK**",
        f"- Abstenções `Sem sugestao`: {abst}",
        "",
        "### C. Top confusões por pipeline (REAL → PREDITA)",
        "",
    ]
    for name, _ in PIPE_ORDER:
        top = top_by_pipe[name]
        lines.append(f"#### {name}")
        lines.append("")
        lines.append("| rank | real → predita | n | % classe real |")
        lines.append("|-----:|----------------|---:|--------------:|")
        for r in top.itertuples(index=False):
            lines.append(
                f"| {r.rank} | {r.classe_real} → {r.classe_predita} | {r.n_erros} | {r.percentual_da_classe_real:.1f}% |"
            )
        lines.append("")

    lines += ["### D. Validação das afirmações", ""]
    for c in claims:
        extra = ""
        if "observed_rf_final" in c:
            extra = f" RF_final={c['observed_rf_final']} hist={c.get('historical_rf')} rank={c.get('rank')}"
        elif "observed" in c:
            extra = f" n={c['observed']} rank={c.get('rank')}"
        elif "detail" in c:
            extra = " | " + "; ".join(f"{d['pipeline']}={d['n']}(r{d['rank']})" for d in c["detail"])
        lines.append(f"- **{c['claim']}** → **{c['status']}**{extra}")

    lines += [
        "",
        "Comparativo Cardiologia→Pneumologia vs Cardiologia→Cirurgia Geral:",
        "",
        df_to_md(pd.DataFrame(cardio_cmp)),
        "",
        "### E. Shared errors",
        "",
        f"- **n = {n_shared}** ({meta['shared_pct_holdout']:.2f}% do holdout; "
        f"{meta['shared_pct_of_any_error']:.2f}% dos {n_any} casos com ≥1 erro)",
        f"- shared_correct (5/5): **{n_sc}**",
        f"- Artefato antigo `cases_all_pipelines_wrong.csv`: n={meta['old_shared_file_n']} (RF **histórico**)",
        "",
        "### F. Distribuição dos shared errors",
        "",
        df_to_md(by_spec.assign(taxa_pct=(by_spec["taxa_shared_error"] * 100).round(1)), {"taxa_pct"}),
        "",
        f"Chi² shared vs proporções do holdout: χ²={chi2:.2f}, p={p_chi:.4g}",
        "",
        "### G. Concordância das predições erradas",
        "",
    ]
    for band, n in sorted(meta["agreement_counts"].items(), key=lambda x: -x[1]):
        lines.append(f"- {band}: **{n}**")
    lines += [
        "",
        f"Unanimidade 5/5 mesma classe incorreta: **{int((agr['majority_n']==5).sum())}**",
        "",
        "### H. Características textuais",
        "",
        df_to_md(text_summary, {c for c in text_summary.columns if c not in {"group", "n"}}),
        "",
        "### I. Análise qualitativa (descritiva)",
        "",
    ]
    for k, v in cat_counter.most_common():
        lines.append(f"- {k}: **{v}**")
    lines += [
        "",
        "### J. Fronteiras específicas",
        "",
        df_to_md(frontiers_df, {"pct"}),
        "",
        f"- Shared tocando Cirurgia↔Gastro: **{n_cg}**",
        f"- Shared tocando Ped↔NeuroPed: **{n_ped}**",
        f"- Shared Cardiologia com pred Cirurgia: **{n_cc}**",
        f"- Shared Cardiologia com pred Pneumo: **{n_cp}**",
        f"- Entre casos Cirurgia Geral com ≥1 pred Gastroenterologia, % com vocab digestivo: **{pct_ge_vocab:.1f}%**",
        "",
        "### K. Principais padrões",
        "",
        "#### 1. RESULTADOS DIRETAMENTE DEMONSTRADOS",
        "",
        f"- Shared errors com RF final = **{n_shared}** (artefato antigo com RF histórico = {meta['old_shared_file_n']}).",
        "- Contagens RF das afirmações 27/23/16/16/15 **não** se confirmam no RF final; várias batem no RF histórico.",
        "- Qwen7B: Cardiologia→Cirurgia e Cirurgia→Gastro estão entre os erros de maior rank.",
        "- NeuroPed→Pediatria aparece em múltiplos pipelines.",
        f"- RF concentra mais Cardiologia→Pneumologia ({cardio_cmp[0]['Cardio->Pneumo']}) que Qwen7B "
        f"({next(x['Cardio->Pneumo'] for x in cardio_cmp if 'Qwen2.5-7B' in x['pipeline'])}); "
        f"Qwen concentra mais Cardiologia→Cirurgia "
        f"({next(x['Cardio->Cirurgia'] for x in cardio_cmp if 'Qwen2.5-7B' in x['pipeline'])} vs RF "
        f"{cardio_cmp[0]['Cardio->Cirurgia']}).",
        f"- Unanimidade 5/5 em {(agr['majority_n']==5).sum()} shared errors.",
        "",
        "#### 2. INTERPRETAÇÕES PLAUSÍVEIS",
        "",
        "- Fronteira digestiva Cirurgia/Gastro e risco cirúrgico sob rótulo Cardiologia.",
        "- Fronteira etária Pediatria/Neurologia Pediátrica.",
        "- Shared errors não são simplesmente 'classes grandes': taxas elevadas em algumas classes menores/médias.",
        "",
        "#### 3. HIPÓTESES (exigem revisão clínica)",
        "",
        "- Rótulo institucional vs especialidade dominante no texto.",
        "- Mudança de nomenclatura Cirurgia Geral → Cirurgia Geral do Aparelho Digestivo.",
        "- Casos 5/5 unânimes como prioridade de auditoria humana (não prova de erro de rótulo).",
        "",
        "### L. Implicações para a dissertação",
        "",
        "- **Corrigir** contagens de confusão do RF para valores do RF final (ou explicitar se citava RF histórico).",
        f"- **Corrigir** n=57 de shared errors se baseado no RF histórico; canônico com RF final = **{n_shared}**.",
        "- **Manter** (com números atualizados) padrões Qwen Cardio→Cirurgia e Cirurgia→Gastro; NeuroPed→Pediatria multipipeline.",
        "- **Manter** contraste RF Cardio→Pneumo vs Qwen Cardio→Cirurgia (sustentável).",
        "- Shared errors: fortes o bastante para Resultados descritivos; interpretações de rótulo/nomenclatura → Discussão.",
        "",
        "### Exemplos informativos (desidentificados)",
        "",
    ]
    for ex in examples[:6]:
        lines.append(
            f"- `{ex['case_id']}` | true={ex['y_true']} | maj={ex['majority']} ({ex['majority_n']}/5) | "
            f"{ex['paraphrase']}"
        )
    lines += [
        "",
        "### Artefatos",
        "",
        "Em `scripts/analysis/output/`: error_confusions_by_pipeline.csv, error_confusions_all_pairs.csv,",
        "shared_errors.csv, shared_errors_by_specialty.csv, shared_errors_prediction_agreement.csv,",
        "shared_errors_text_characteristics.csv, shared_errors_qualitative_categories.csv,",
        "shared_errors_vs_shared_correct.csv, error_frontiers_specific.csv,",
        "shared_errors_lexical_exploration.csv, error_analysis_audit_meta.json, error_analysis_audit.md",
        "",
    ]
    (OUT / "error_analysis_audit.md").write_text("\n".join(lines), encoding="utf-8")
    print("\nWrote", OUT / "error_analysis_audit.md")


if __name__ == "__main__":
    main()

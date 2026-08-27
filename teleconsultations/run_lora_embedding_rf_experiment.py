"""
Experimento: embeddings do Qwen+LoRA -> RandomForest -> SHAP.

Objetivo:
- comparar com baseline RF sem LoRA usando o mesmo split temporal;
- avaliar se a representacao do LoRA melhora a classificacao tabular.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
import torch
from peft import PeftModel
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, cohen_kappa_score, recall_score, top_k_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from teleconsultations.clinical_explain import extract_clinical_signals, render_clinical_nl
from teleconsultations.dataset import build_classification_table, load_internal


def _log(msg: str) -> None:
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now}] {msg}", flush=True)


def _load_json(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _temporal_split(df: pd.DataFrame, test_size: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    ts = pd.to_datetime(df["registration_datetime"], errors="coerce", utc=True)
    valid = df[ts.notna()].copy()
    ordered = valid.assign(_ts=ts[ts.notna()].values).sort_values("_ts")
    n_test = max(1, int(round(len(ordered) * test_size)))
    n_test = min(n_test, len(ordered) - 1)
    train_df = ordered.iloc[:-n_test].drop(columns=["_ts"])
    test_df = ordered.iloc[-n_test:].drop(columns=["_ts"])
    return train_df, test_df


def _norm_label_set(labels: list[str]) -> list[str]:
    return [str(x) for x in labels]


def _critical_recall(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str], critical: list[str]) -> float | None:
    if not critical:
        return None
    class_to_idx = {name: i for i, name in enumerate(class_names)}
    used = [c for c in critical if c in class_to_idx]
    if not used:
        return None
    labels_idx = [class_to_idx[c] for c in used]
    rec = recall_score(y_true, y_pred, labels=labels_idx, average="macro", zero_division=0)
    return float(rec)


def _multiclass_brier(y_true_enc: np.ndarray, proba_full: np.ndarray, n_classes: int) -> float:
    y_true_oh = np.eye(n_classes, dtype=float)[y_true_enc]
    return float(np.mean(np.sum((proba_full - y_true_oh) ** 2, axis=1)))


def _latency_ms(model: Any, x_test: np.ndarray, max_samples: int = 200) -> tuple[float, float]:
    n = x_test.shape[0]
    if n == 0:
        return 0.0, 0.0
    sample_n = min(n, max_samples)
    idxs = np.linspace(0, n - 1, sample_n, dtype=int)
    lat = []
    for i in idxs:
        x_row = x_test[i].reshape(1, -1)
        t0 = time.perf_counter()
        model.predict_proba(x_row)
        t1 = time.perf_counter()
        lat.append((t1 - t0) * 1000.0)
    arr = np.asarray(lat, dtype=float)
    return float(np.percentile(arr, 50)), float(np.percentile(arr, 95))


def _fit_rf(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    n_estimators: int,
    max_depth: int,
    min_samples_leaf: int,
    max_features: str,
    class_weight_mode: str,
    random_state: int,
) -> RandomForestClassifier:
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=None if max_depth <= 0 else max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        random_state=random_state,
        n_jobs=-1,
        class_weight=class_weight_mode,
    )
    clf.fit(x_train, y_train)
    return clf


def _tune_rf_temporal(
    *,
    x_train: np.ndarray,
    y_train: np.ndarray,
    val_fraction: float,
    random_state: int,
) -> tuple[dict[str, Any], float]:
    n = len(x_train)
    n_val = max(1, int(round(n * val_fraction)))
    n_val = min(n_val, n - 1)
    split = n - n_val
    x_fit, y_fit = x_train[:split], y_train[:split]
    x_val, y_val = x_train[split:], y_train[split:]

    # Busca curta para manter custo controlado.
    grid = list(
        itertools.product(
            [300, 500],
            [0, 24],
            [1, 2],
            ["sqrt", "log2"],
            ["balanced_subsample", "balanced"],
        )
    )
    best_cfg: dict[str, Any] | None = None
    best_macro = -1.0
    for n_estimators, max_depth, min_samples_leaf, max_features, class_weight_mode in grid:
        clf = _fit_rf(
            x_fit,
            y_fit,
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            class_weight_mode=class_weight_mode,
            random_state=random_state,
        )
        pred_val = clf.predict(x_val)
        rep = classification_report(y_val, pred_val, output_dict=True, zero_division=0)
        macro = float(rep["macro avg"]["f1-score"])
        if macro > best_macro:
            best_macro = macro
            best_cfg = {
                "n_estimators": int(n_estimators),
                "max_depth": int(max_depth),
                "min_samples_leaf": int(min_samples_leaf),
                "max_features": str(max_features),
                "class_weight_mode": str(class_weight_mode),
            }
    if best_cfg is None:
        raise RuntimeError("Falha no tuning do RandomForest.")
    return best_cfg, best_macro


def _extract_embeddings(
    *,
    texts: list[str],
    model: Any,
    tokenizer: Any,
    device: str,
    max_length: int,
    batch_size: int,
) -> np.ndarray:
    outs: list[np.ndarray] = []
    total = max(1, (len(texts) + batch_size - 1) // batch_size)
    _log(f"Inicio extracao embeddings: n_textos={len(texts)}, batch_size={batch_size}, total_batches={total}, device={device}")
    for i in range(0, len(texts), batch_size):
        batch_idx = (i // batch_size) + 1
        batch = texts[i : i + batch_size]
        tok = tokenizer(
            batch,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            padding=True,
        )
        if device == "cuda":
            tok = {k: v.to("cuda") for k, v in tok.items()}
        with torch.no_grad():
            out = model(**tok, output_hidden_states=True, return_dict=True)
        hid = out.hidden_states[-1]  # [B, T, H]
        mask = tok["attention_mask"].unsqueeze(-1).float()
        summed = (hid * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-6)
        pooled = summed / counts
        outs.append(pooled.detach().cpu().numpy())
        if batch_idx == 1 or batch_idx % 10 == 0 or batch_idx == total:
            _log(f"Embeddings progresso: batch={batch_idx}/{total}")
    _log("Extracao embeddings finalizada")
    return np.vstack(outs)


def _build_explanations_df(
    *,
    model: RandomForestClassifier,
    x_test: np.ndarray,
    y_true_names: np.ndarray,
    pred_names: np.ndarray,
    pred_encoded: np.ndarray,
    top_features: int,
    max_rows: int,
) -> pd.DataFrame:
    x = np.asarray(x_test, dtype=float)
    rows = min(max_rows, len(x))
    if rows <= 0:
        return pd.DataFrame()
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(x[:rows], check_additivity=False)
    items = []
    for i in range(rows):
        pred_label = pred_names[i]
        cls_idx = int(pred_encoded[i])
        sv = shap_values[cls_idx][i]
        pos_idx = np.argsort(-sv)[:top_features]
        neg_idx = np.argsort(sv)[:top_features]
        pos = [{"feature": f"dim_{int(j)}", "value": float(sv[j])} for j in pos_idx]
        neg = [{"feature": f"dim_{int(j)}", "value": float(sv[j])} for j in neg_idx]
        items.append(
            {
                "row_id": int(i),
                "true_label": str(y_true_names[i]),
                "pred_label": str(pred_label),
                "top_positive_features_json": json.dumps(pos, ensure_ascii=False),
                "top_negative_features_json": json.dumps(neg, ensure_ascii=False),
            }
        )
    return pd.DataFrame(items)


def _render_shap_nl(pred_label: str, pos_json: str, neg_json: str, top_n: int = 3) -> str:
    try:
        pos = json.loads(pos_json) if pos_json else []
    except Exception:
        pos = []
    try:
        neg = json.loads(neg_json) if neg_json else []
    except Exception:
        neg = []
    pos_items = [f"{it.get('feature')} ({float(it.get('value', 0.0)):.4f})" for it in pos[:top_n]]
    neg_items = [f"{it.get('feature')} ({float(it.get('value', 0.0)):.4f})" for it in neg[:top_n]]
    pos_txt = ", ".join(pos_items) if pos_items else "sem destaque positivo"
    neg_txt = ", ".join(neg_items) if neg_items else "sem destaque negativo"
    return (
        f"Predicao sugerida: {pred_label}. "
        f"Dimensoes que mais favorecem a classe: {pos_txt}. "
        f"Dimensoes que mais reduzem suporte: {neg_txt}. "
        "Nota: dim_* sao dimensoes latentes do embedding e nao conceitos clinicos diretos."
    )


def _confidence_band(conf: float) -> str:
    if conf >= 0.75:
        return "alta"
    if conf >= 0.50:
        return "moderada"
    return "baixa"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/lora/v2_lite_qwen25_3b.json"))
    parser.add_argument("--adapter-dir", type=Path, default=None)
    parser.add_argument(
        "--no-lora",
        action="store_true",
        help="Usa apenas o backbone Qwen (sem adapter PEFT); comparacao de extracao de embeddings.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("teleconsultations/processed/experiments/lora_embedding_rf"))
    parser.add_argument("--validation-mode", type=str, default="temporal_holdout", choices=["temporal_holdout", "random_holdout"])
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-test-samples", type=int, default=0)
    parser.add_argument("--explain", action="store_true")
    parser.add_argument("--top-features", type=int, default=12)
    parser.add_argument("--max-explain-rows", type=int, default=120)
    parser.add_argument("--tune-rf", action="store_true")
    parser.add_argument("--tune-val-fraction", type=float, default=0.15)
    parser.add_argument("--calibrate-proba", action="store_true")
    parser.add_argument("--fallback-threshold", type=float, default=0.0)
    parser.add_argument("--rf-random-state", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    _log("Experimento iniciado")
    cfg = _load_json(args.config)
    exp_id = str(cfg.get("experiment_id", args.config.stem))
    base_model = str(cfg["base_model"])
    critical = _norm_label_set(cfg.get("evaluation", {}).get("critical_classes", []))
    output_dir = _ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    use_lora = not bool(args.no_lora)
    adapter_dir: Path | None = args.adapter_dir
    if use_lora:
        if adapter_dir is None:
            adapter_dir = _ROOT / f"teleconsultations/processed/experiments/v2_latest_slm_lora/{exp_id}_full/adapter"
        if not adapter_dir.is_dir():
            raise FileNotFoundError(f"Adapter LoRA nao encontrado: {adapter_dir}")
    else:
        adapter_dir = None
    _log(f"Config carregada: base_model={base_model}")
    _log(f"LoRA: {'sim' if use_lora else 'nao (base only)'}")
    if use_lora and adapter_dir is not None:
        _log(f"Adapter: {adapter_dir}")

    _log("Construindo tabela de classificacao")
    df = build_classification_table(
        load_internal(),
        target_mode="single",
        status="completed",
        min_label_count=5,
        with_code_dict=True,
        include_cid10=False,
    )
    _log(f"Tabela pronta: n_amostras={len(df)}")

    if args.validation_mode == "random_holdout":
        train_df, test_df = train_test_split(df, test_size=args.test_size, random_state=42, stratify=df["specialty_label"])
    else:
        train_df, test_df = _temporal_split(df, test_size=args.test_size)
    _log(f"Split pronto: train={len(train_df)}, test={len(test_df)}, mode={args.validation_mode}")

    if args.max_train_samples > 0:
        train_df = train_df.head(min(args.max_train_samples, len(train_df)))
    if args.max_test_samples > 0:
        test_df = test_df.head(min(args.max_test_samples, len(test_df)))
    _log(f"Amostras efetivas: train={len(train_df)}, test={len(test_df)}")

    _log("Carregando tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_cuda = torch.cuda.is_available()
    if use_cuda:
        _log("Carregando modelo base em CUDA 4-bit")
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
        base = AutoModelForCausalLM.from_pretrained(base_model, quantization_config=bnb, device_map="auto", trust_remote_code=True)
        device = "cuda"
    else:
        _log("Carregando modelo base em CPU")
        base = AutoModelForCausalLM.from_pretrained(base_model, trust_remote_code=True)
        base.to("cpu")
        device = "cpu"
    if use_lora:
        _log("Aplicando adapter LoRA")
        model = PeftModel.from_pretrained(base, str(adapter_dir))
    else:
        model = base
    model.eval()
    _log("Modelo pronto para extracao de embeddings")

    _log("Extraindo embeddings de treino")
    x_train = _extract_embeddings(
        texts=train_df["primary_text"].astype(str).tolist(),
        model=model,
        tokenizer=tokenizer,
        device=device,
        max_length=args.max_length,
        batch_size=args.batch_size,
    )
    _log(f"Embeddings treino prontos: shape={x_train.shape}")
    _log("Extraindo embeddings de teste")
    x_test = _extract_embeddings(
        texts=test_df["primary_text"].astype(str).tolist(),
        model=model,
        tokenizer=tokenizer,
        device=device,
        max_length=args.max_length,
        batch_size=args.batch_size,
    )
    _log(f"Embeddings teste prontos: shape={x_test.shape}")

    _log("Codificando labels e treinando RandomForest")
    le = LabelEncoder()
    y_train_raw = train_df["specialty_label"].astype(str).values
    y_test_raw = test_df["specialty_label"].astype(str).values
    y_train = le.fit_transform(y_train_raw)
    known = set(str(x) for x in le.classes_.tolist())
    known_mask = np.asarray([str(x) in known for x in y_test_raw], dtype=bool)
    if not bool(np.all(known_mask)):
        dropped = int((~known_mask).sum())
        _log(f"Removendo {dropped} linhas de teste com classes fora do treino (temporal drift).")
        x_test = x_test[known_mask]
        test_df = test_df.iloc[known_mask].copy()
        y_test_raw = y_test_raw[known_mask]
    y_test = le.transform(y_test_raw)

    tuned_cfg = None
    tune_macro = None
    if args.tune_rf:
        _log("Tuning rapido do RandomForest (validacao temporal interna)")
        tuned_cfg, tune_macro = _tune_rf_temporal(
            x_train=x_train,
            y_train=y_train,
            val_fraction=float(args.tune_val_fraction),
            random_state=int(args.rf_random_state),
        )
        _log(f"Melhor config RF: {tuned_cfg} (macro_f1_val={tune_macro:.4f})")
    rf_cfg = tuned_cfg or {
        "n_estimators": 300,
        "max_depth": 0,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
        "class_weight_mode": "balanced_subsample",
    }
    clf = _fit_rf(
        x_train,
        y_train,
        n_estimators=int(rf_cfg["n_estimators"]),
        max_depth=int(rf_cfg["max_depth"]),
        min_samples_leaf=int(rf_cfg["min_samples_leaf"]),
        max_features=str(rf_cfg["max_features"]),
        class_weight_mode=str(rf_cfg["class_weight_mode"]),
        random_state=int(args.rf_random_state),
    )
    predictor: Any = clf
    if args.calibrate_proba:
        _log("Calibrando probabilidades (sigmoid, cv=3)")
        predictor = CalibratedClassifierCV(estimator=clf, method="sigmoid", cv=3)
        predictor.fit(x_train, y_train)
    _log("RandomForest treinado; executando predicao")
    pred = predictor.predict(x_test)
    proba = predictor.predict_proba(x_test)
    _log("Predicao concluida; calculando metricas")

    classes = np.arange(len(le.classes_))
    proba_full = np.zeros((proba.shape[0], len(le.classes_)), dtype=float)
    proba_full[:, clf.classes_] = proba

    pred_with_fallback = pred.copy()
    max_conf = np.max(proba_full, axis=1)
    fallback_threshold = float(args.fallback_threshold)
    fallback_mask = max_conf < fallback_threshold if fallback_threshold > 0 else np.zeros(len(pred_with_fallback), dtype=bool)
    pred_with_fallback[fallback_mask] = -1

    report = classification_report(
        y_test,
        pred_with_fallback,
        labels=classes,
        target_names=le.classes_,
        output_dict=True,
        zero_division=0,
    )
    kappa = cohen_kappa_score(y_test, pred_with_fallback)
    top3_acc = top_k_accuracy_score(y_test, proba_full, k=3, labels=classes)
    brier = _multiclass_brier(y_test, proba_full, len(le.classes_))
    crit = _critical_recall(y_test, pred_with_fallback, le.classes_.tolist(), critical)
    p50, p95 = _latency_ms(predictor, x_test)
    fallback_rate = float(np.mean(fallback_mask.astype(float)))

    accuracy = float(np.mean(y_test == pred_with_fallback))
    metrics = {
        "experiment_id": f"{exp_id}_{'lora' if use_lora else 'base'}_embedding_rf",
        "base_model": base_model,
        "lora_enabled": use_lora,
        "adapter_dir": str(adapter_dir) if adapter_dir is not None else None,
        "validation_mode": args.validation_mode,
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "embedding_dim": int(x_train.shape[1]),
        "accuracy": accuracy,
        "top3_accuracy": float(top3_acc),
        "cohen_kappa": float(kappa),
        "brier_score": float(brier),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "critical_recall_macro": crit,
        "fallback_rate": fallback_rate,
        "latency_p50_ms": float(p50),
        "latency_p95_ms": float(p95),
        "device_embeddings": device,
        "explainability_enabled": bool(args.explain),
        "rf_config": rf_cfg,
        "rf_tuned": bool(args.tune_rf),
        "rf_tuning_macro_f1_val": tune_macro,
        "proba_calibrated": bool(args.calibrate_proba),
        "fallback_threshold": fallback_threshold,
    }

    y_pred_raw_names = le.inverse_transform(pred)
    y_pred_names = np.where(fallback_mask, "Sem sugestao", y_pred_raw_names)
    pred_df = pd.DataFrame(
        {
            "y_true": le.inverse_transform(y_test),
            "y_pred": y_pred_names,
            "y_pred_raw": y_pred_raw_names,
            "confidence_top1": max_conf,
            "is_fallback": fallback_mask.astype(int),
            "primary_text": test_df["primary_text"].astype(str).values,
        }
    )
    _write_json(output_dir / "lora_embedding_rf_metrics.json", metrics)
    pred_df.to_csv(output_dir / "lora_embedding_rf_predictions.csv", index=False, encoding="utf-8")
    _log("Artefatos principais salvos")

    if args.explain:
        _log("Iniciando etapa SHAP")
        explain_df = _build_explanations_df(
            model=clf,
            x_test=x_test,
            y_true_names=pred_df["y_true"].values,
            pred_names=pred_df["y_pred_raw"].values,
            pred_encoded=pred,
            top_features=args.top_features,
            max_rows=args.max_explain_rows,
        )
        explain_df["explanation_nl"] = [
            _render_shap_nl(
                str(row["pred_label"]),
                str(row["top_positive_features_json"]),
                str(row["top_negative_features_json"]),
            )
            for _, row in explain_df.iterrows()
        ]
        if not explain_df.empty:
            pred_df = pred_df.copy()
            row_to_text = {
                int(r["row_id"]): str(r["explanation_nl"])
                for _, r in explain_df.iterrows()
                if "row_id" in explain_df.columns
            }
            pred_df["shap_explanation_nl"] = [row_to_text.get(i, "") for i in range(len(pred_df))]
            pred_df["shap_explanation_nl_clinico"] = [
                render_clinical_nl(
                    predicted_label=str(pred_df.iloc[i]["y_pred"]),
                    confidence=float(pred_df.iloc[i]["confidence_top1"]),
                    signals=extract_clinical_signals(str(pred_df.iloc[i].get("primary_text", ""))).get("signals", []),
                    red_flags=extract_clinical_signals(str(pred_df.iloc[i].get("primary_text", ""))).get("red_flags", []),
                    review_recommended=bool(int(pred_df.iloc[i]["is_fallback"])),
                    block_for_human_review=bool(int(pred_df.iloc[i]["is_fallback"])),
                    rationale_hint=(
                        f"Confianca { _confidence_band(float(pred_df.iloc[i]['confidence_top1'])) } "
                        "e evidencias SHAP em embeddings latentes."
                    ),
                )
                for i in range(len(pred_df))
            ]
            pred_df.to_csv(output_dir / "lora_embedding_rf_predictions.csv", index=False, encoding="utf-8")
        explain_df.to_csv(output_dir / "lora_embedding_rf_explanations.csv", index=False, encoding="utf-8")
        _log("SHAP finalizado e salvo")

    elapsed = time.perf_counter() - t0
    _log(f"Experimento finalizado em {elapsed:.1f}s")
    print(json.dumps({"status": "completed", "output_dir": str(output_dir)}, ensure_ascii=False))


if __name__ == "__main__":
    main()


"""
QLoRA training/eval runner (Hugging Face Transformers + PEFT).

Uso:
  python teleconsultations/train_lora_hf.py --config configs/lora/specialty_random_holdout/qwen2.5_3b.json --mode smoke
  python teleconsultations/train_lora_hf.py --config configs/lora/specialty_random_holdout/qwen2.5_3b.json --mode full
  python teleconsultations/train_lora_hf.py --config configs/lora/specialty_random_holdout/gemma2_2b.json --mode full
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, recall_score

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from teleconsultations.dataset import build_classification_table, load_internal
from teleconsultations.operational_explain import (
    build_operational_explanation_generation,
    render_operational_generation_nl,
)
from teleconsultations.clinical_explain import extract_clinical_signals, render_clinical_nl
from teleconsultations.slm_benchmark_specialty_prompt import (
    PROMPT_VERSION_CHAT_JSON_V3,
    build_chat_messages,
    coerce_specialty_field,
    extract_json_object,
    is_json_abstention_value,
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_json(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _safe_import_lora_stack() -> tuple[Any, Any, Any, Any, Any, Any]:
    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            DataCollatorForLanguageModeling,
            Trainer,
            TrainingArguments,
        )
    except Exception as exc:
        raise RuntimeError(
            "Dependencias de LoRA nao encontradas. Instale antes com:\n"
            "  pip install torch transformers peft bitsandbytes datasets accelerate\n"
            f"Erro original: {exc}"
        ) from exc
    return (
        torch,
        Dataset,
        LoraConfig,
        get_peft_model,
        (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            DataCollatorForLanguageModeling,
            Trainer,
            TrainingArguments,
        ),
        None,
    )


def _prompt_version_from_config(config: dict[str, Any]) -> str:
    return str(config.get("dataset", {}).get("prompt_version", "legacy_text"))


def _load_specialty_vocab(config: dict[str, Any], train_df: pd.DataFrame) -> list[str]:
    ds = config.get("dataset", {})
    vocab_path = ds.get("specialty_vocab_json")
    if vocab_path:
        p = Path(vocab_path)
        if not p.is_file():
            p = _ROOT / vocab_path
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return sorted(str(x) for x in data)
    labels = train_df["specialty_label"].astype(str).unique().tolist()
    return sorted(labels)


def _text_column_from_config(config: dict[str, Any]) -> str:
    return str(config.get("dataset", {}).get("text_column", "primary_text"))


def _row_primary_text(row: pd.Series, text_column: str) -> str:
    return str(row[text_column]).strip()


def _load_train_test_dataframes(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    ds = config.get("dataset", {})
    train_csv = ds.get("train_csv")
    test_csv = ds.get("test_csv")
    if train_csv and test_csv:
        train_path = Path(train_csv)
        test_path = Path(test_csv)
        if not train_path.is_file():
            train_path = _ROOT / train_csv
        if not test_path.is_file():
            test_path = _ROOT / test_csv
        train_df = pd.read_csv(train_path, low_memory=False, encoding="utf-8", encoding_errors="replace")
        test_df = pd.read_csv(test_path, low_memory=False, encoding="utf-8", encoding_errors="replace")
        return train_df, test_df

    df = build_classification_table(
        load_internal(),
        target_mode="single",
        status="completed",
        min_label_count=5,
        with_code_dict=True,
        include_cid10=False,
    )
    test_size = float(config.get("evaluation", {}).get("test_size", 0.2))
    return _temporal_split(df, test_size=test_size)


def _temporal_split(df: pd.DataFrame, test_size: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    ts = pd.to_datetime(df["registration_datetime"], errors="coerce", utc=True)
    valid = df[ts.notna()].copy()
    ordered = valid.assign(_ts=ts[ts.notna()].values).sort_values("_ts")
    n_test = max(1, int(round(len(ordered) * test_size)))
    n_test = min(n_test, len(ordered) - 1)
    train_df = ordered.iloc[:-n_test].drop(columns=["_ts"])
    test_df = ordered.iloc[-n_test:].drop(columns=["_ts"])
    return train_df, test_df


# Phi-3 instruct costuma exigir contexto de sistema; sem isso, o 4-bit pode gerar lixo nao alinhado ao rotulo.
_SYSTEM_CLASSIFY_PT = (
    "Voce e um assistente de triagem clinica. "
    "Classifique cada caso em exatamente UMA especialidade medica (em portugues do Brasil). "
    "Responda somente com o nome da especialidade, sem comentarios."
)


def _cap_clinical_text(text: str, max_chars: int = 8000) -> str:
    s = str(text).strip()
    if len(s) <= max_chars:
        return s
    return s[: max_chars - 30] + "\n[... texto truncado ...]"


def _mk_instruction(text: str) -> str:
    text = _cap_clinical_text(text)
    return (
        "Classifique a solicitacao clinica em uma especialidade medica.\n"
        "Responda apenas com o nome da especialidade.\n\n"
        f"Texto clinico:\n{text}\n\nEspecialidade:"
    )


def _tokenizer_has_chat_template(tokenizer: Any) -> bool:
    tpl = getattr(tokenizer, "chat_template", None)
    return bool(tpl and str(tpl).strip())


def _chat_system_message(tokenizer: Any) -> str | None:
    p = str(getattr(tokenizer, "name_or_path", "") or "").lower()
    if "phi" in p:
        return _SYSTEM_CLASSIFY_PT
    return None


def _format_assistant_label(label: str, *, prompt_version: str) -> str:
    lab = str(label).strip()
    if prompt_version == PROMPT_VERSION_CHAT_JSON_V3:
        return json.dumps({"specialty": lab}, ensure_ascii=False)
    return lab


def _format_train_sequence(
    tokenizer: Any,
    primary_text: str,
    label: str,
    *,
    specialty_list: list[str],
    prompt_version: str,
) -> str:
    """Treina no mesmo formato em que avaliamos (chat para instruct, texto cru caso contrario)."""
    lab = _format_assistant_label(label, prompt_version=prompt_version)
    if prompt_version == PROMPT_VERSION_CHAT_JSON_V3 and _tokenizer_has_chat_template(tokenizer):
        model_id = str(getattr(tokenizer, "name_or_path", "") or "")
        messages = build_chat_messages(
            primary_text=primary_text,
            specialty_list=specialty_list,
            prompt_version=PROMPT_VERSION_CHAT_JSON_V3,
            model_id=model_id,
        )
        messages.append({"role": "assistant", "content": lab})
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
        )

    user_msg = _mk_instruction(primary_text).strip()
    if _tokenizer_has_chat_template(tokenizer):
        messages: list[dict[str, str]] = []
        sysm = _chat_system_message(tokenizer)
        if sysm:
            messages.append({"role": "system", "content": sysm})
        messages.extend(
            [
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": lab},
            ]
        )
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
        )
    return f"{user_msg} {lab}"


def _format_eval_prompt(
    tokenizer: Any,
    primary_text: str,
    *,
    specialty_list: list[str],
    prompt_version: str,
) -> str:
    """Prompt de inferencia alinhado ao treino (Phi/Qwen instruct usam chat_template)."""
    if prompt_version == PROMPT_VERSION_CHAT_JSON_V3 and _tokenizer_has_chat_template(tokenizer):
        model_id = str(getattr(tokenizer, "name_or_path", "") or "")
        messages = build_chat_messages(
            primary_text=primary_text,
            specialty_list=specialty_list,
            prompt_version=PROMPT_VERSION_CHAT_JSON_V3,
            model_id=model_id,
        )
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )

    user_msg = _mk_instruction(primary_text).strip()
    if _tokenizer_has_chat_template(tokenizer):
        messages: list[dict[str, str]] = []
        sysm = _chat_system_message(tokenizer)
        if sysm:
            messages.append({"role": "system", "content": sysm})
        messages.append({"role": "user", "content": user_msg})
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )
    return user_msg


def _strip_generation_artifacts(text: str) -> str:
    """Remove marcadores estilo <|assistant|> que atrapalham o parse do rotulo."""
    t = re.sub(r"<\|[^|]+\|>", " ", text)
    t = re.sub(r"<\|endoftext\|>", " ", t, flags=re.IGNORECASE)
    return t


def _model_from_pretrained_kwargs(base_model: str) -> dict[str, Any]:
    """Phi-3.5 ja esta no transformers; remote code legado quebra DynamicCache na geracao."""
    kw: dict[str, Any] = {}
    if "phi" in base_model.lower():
        kw["attn_implementation"] = "eager"
        kw["trust_remote_code"] = False
    else:
        kw["trust_remote_code"] = True
    return kw


def _eos_token_ids_for_generate(tokenizer: Any) -> int | list[int]:
    """Para modelos tipo Phi, parar em <|end|> evita gerar ate o teto de max_new_tokens."""
    ids: list[int] = []
    if tokenizer.eos_token_id is not None:
        ids.append(int(tokenizer.eos_token_id))
    for tok in ("<|end|>", "<|endoftext|>"):
        try:
            tid = tokenizer.convert_tokens_to_ids(tok)
        except Exception:
            continue
        if isinstance(tid, int) and tid >= 0 and tid not in ids:
            unk = getattr(tokenizer, "unk_token_id", None)
            if unk is None or tid != unk:
                ids.append(tid)
    if len(ids) <= 1:
        return ids[0] if ids else int(tokenizer.eos_token_id or 0)
    return ids


def _build_lm_samples(
    df: pd.DataFrame,
    tokenizer: Any,
    *,
    specialty_list: list[str],
    prompt_version: str,
    text_column: str = "primary_text",
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    chat = _tokenizer_has_chat_template(tokenizer)
    for _, row in df.iterrows():
        label = str(row["specialty_label"]).strip()
        text = _row_primary_text(row, text_column)
        full = _format_train_sequence(
            tokenizer,
            text,
            label,
            specialty_list=specialty_list,
            prompt_version=prompt_version,
        )
        item: dict[str, Any] = {"text": full, "label": label}
        if chat:
            item["loss_prefix"] = _format_eval_prompt(
                tokenizer,
                text,
                specialty_list=specialty_list,
                prompt_version=prompt_version,
            )
        out.append(item)
    return out


def _extract_prediction(
    generated: str,
    known_labels: set[str],
    *,
    prompt_version: str,
) -> str:
    if prompt_version == PROMPT_VERSION_CHAT_JSON_V3:
        ok, obj = extract_json_object(generated)
        if ok and isinstance(obj, dict) and "specialty" in obj:
            val = coerce_specialty_field(obj["specialty"])
            if is_json_abstention_value(val) or val == "":
                return "Sem sugestao"
            if val in known_labels:
                return val
            return _extract_label(val, known_labels)
        return "Sem sugestao"
    return _extract_label(generated, known_labels)


def _extract_label(generated: str, known_labels: set[str]) -> str:
    def _norm(s: str) -> str:
        t = unicodedata.normalize("NFKD", s)
        t = "".join(ch for ch in t if not unicodedata.combining(ch))
        t = t.lower().strip()
        t = re.sub(r"[\s\t\r\n]+", " ", t)
        t = re.sub(r"[^a-z0-9à-ÿ ]", " ", t)
        t = re.sub(r"\s+", " ", t).strip()
        return t

    txt = _strip_generation_artifacts(generated)
    txt = txt.replace("Especialidade:", " ").replace("especialidade:", " ")
    by_norm = {_norm(lbl): lbl for lbl in known_labels}
    # Preferir rotulos mais longos ao casar por substring (ex.: Neurologia Pediatrica vs Neurologia).
    sorted_labels = sorted(known_labels, key=lambda x: len(_norm(x)), reverse=True)

    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    for clean in reversed(lines):
        clean = clean.strip(" .,:;\"'`-")
        c_norm = _norm(clean)
        if c_norm in by_norm:
            return by_norm[c_norm]
        for raw_lbl in sorted_labels:
            n_lbl = _norm(raw_lbl)
            if n_lbl and c_norm.startswith(n_lbl):
                return raw_lbl
            # Evita falso positivo em texto longo/prompt inteiro; so aceita match parcial em saida curta.
            if n_lbl and len(c_norm) <= 48 and (n_lbl in c_norm or c_norm in n_lbl):
                return raw_lbl

    return "Sem sugestao"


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


@dataclass
class EvalResult:
    metrics: dict[str, Any]
    predictions_df: pd.DataFrame


def _tokenize_eval_inputs(
    tokenizer: Any,
    prompt: str,
    *,
    max_input_tokens: int,
    device: str,
) -> dict[str, Any]:
    """Trunca pela esquerda (preserva fim do relato clinico no prompt)."""
    prev_side = getattr(tokenizer, "truncation_side", "right")
    tokenizer.truncation_side = "left"
    try:
        enc = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=max_input_tokens,
            add_special_tokens=True,
        )
    finally:
        tokenizer.truncation_side = prev_side
    if device == "cuda":
        enc = {k: v.to("cuda") for k, v in enc.items()}
    return enc


def _evaluate_generation(
    *,
    model: Any,
    tokenizer: Any,
    eval_df: pd.DataFrame,
    critical_classes: list[str],
    device: str,
    max_samples: int | None = None,
    specialty_list: list[str] | None = None,
    prompt_version: str = "legacy_text",
    max_input_tokens: int = 1024,
    text_column: str = "primary_text",
) -> EvalResult:
    rows = eval_df if max_samples is None else eval_df.head(max_samples)
    # Rotulos de todo o holdout: evita "Sem sugestao" quando o modelo acerta classe fora do mini-lote.
    known_labels = set(eval_df["specialty_label"].astype(str).tolist())
    vocab = specialty_list or sorted(known_labels)

    y_true: list[str] = []
    y_pred: list[str] = []
    source_texts: list[str] = []
    lat_ms: list[float] = []

    max_new_tokens = 64 if prompt_version == PROMPT_VERSION_CHAT_JSON_V3 else (
        32 if _tokenizer_has_chat_template(tokenizer) else 16
    )
    is_phi = "phi" in str(getattr(tokenizer, "name_or_path", "")).lower()
    if is_phi and prompt_version == PROMPT_VERSION_CHAT_JSON_V3:
        max_new_tokens = 32
    n_rows = len(rows)
    log_every = max(1, min(50, n_rows // 10 or 1))
    phi_use_cache = is_phi  # Phi nativo (trust_remote_code=False) suporta KV cache

    for i, (_, row) in enumerate(rows.iterrows(), start=1):
        prompt = _format_eval_prompt(
            tokenizer,
            _row_primary_text(row, text_column),
            specialty_list=vocab,
            prompt_version=prompt_version,
        )
        inputs = _tokenize_eval_inputs(
            tokenizer,
            prompt,
            max_input_tokens=max_input_tokens,
            device=device,
        )
        t0 = time.perf_counter()
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "pad_token_id": tokenizer.eos_token_id,
            "eos_token_id": _eos_token_ids_for_generate(tokenizer),
            # Phi legado (trust_remote_code=True) quebrava DynamicCache; modelo nativo usa cache.
            "use_cache": phi_use_cache if is_phi else True,
        }
        if is_phi:
            gen_kwargs["repetition_penalty"] = 1.12
        out = model.generate(**inputs, **gen_kwargs)
        t1 = time.perf_counter()
        lat_ms.append((t1 - t0) * 1000.0)
        input_len = int(inputs["input_ids"].shape[1])
        gen_ids = out[0][input_len:]
        gen = _strip_generation_artifacts(
            tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        )
        pred = _extract_prediction(gen, known_labels, prompt_version=prompt_version) if gen else "Sem sugestao"
        y_true.append(str(row["specialty_label"]))
        y_pred.append(pred)
        source_texts.append(_row_primary_text(row, text_column))
        if i == 1 or i % log_every == 0 or i == n_rows:
            print(f"[eval] {i}/{n_rows} lat_ms={lat_ms[-1]:.0f}", flush=True)

    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    crit = _critical_recall(y_true, y_pred, critical_classes)
    fallback_rate = float(sum(1 for p in y_pred if p == "Sem sugestao") / max(1, len(y_pred)))
    metrics = {
        "n_eval": int(len(y_true)),
        "accuracy": float(report["accuracy"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "critical_recall_macro": crit,
        "fallback_rate": fallback_rate,
        "latency_p50_ms": float(np.percentile(lat_ms, 50)),
        "latency_p95_ms": float(np.percentile(lat_ms, 95)),
        "device": device,
    }
    pred_df = pd.DataFrame({"y_true": y_true, "y_pred": y_pred, "primary_text": source_texts})
    return EvalResult(metrics=metrics, predictions_df=pred_df)


def _load_model_tokenizer(
    *,
    base_model: str,
    training_cfg: dict[str, Any],
    device_pref: str,
) -> tuple[Any, Any, str]:
    (
        torch,
        _Dataset,
        _LoraConfig,
        _get_peft_model,
        hf_stack,
        _,
    ) = _safe_import_lora_stack()
    (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        _DataCollatorForLanguageModeling,
        _Trainer,
        _TrainingArguments,
    ) = hf_stack

    use_cuda = device_pref == "cuda" and torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    m_kw = _model_from_pretrained_kwargs(base_model)
    if use_cuda and training_cfg.get("load_in_4bit", False):
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=training_cfg.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_use_double_quant=bool(training_cfg.get("bnb_4bit_use_double_quant", True)),
            bnb_4bit_compute_dtype=getattr(torch, training_cfg.get("bnb_4bit_compute_dtype", "float16")),
        )
        device_map = training_cfg.get("inference_device_map", "auto")
        load_kw: dict[str, Any] = {
            "quantization_config": bnb_cfg,
            "device_map": device_map,
            "low_cpu_mem_usage": True,
            **m_kw,
        }
        max_memory = training_cfg.get("inference_max_memory")
        if max_memory:
            load_kw["max_memory"] = max_memory
        if training_cfg.get("inference_cpu_offload"):
            load_kw["llm_int8_enable_fp32_cpu_offload"] = True
        offload_dir = training_cfg.get("inference_offload_folder")
        if offload_dir:
            load_kw["offload_folder"] = str(offload_dir)
        model = AutoModelForCausalLM.from_pretrained(base_model, **load_kw)
    else:
        model = AutoModelForCausalLM.from_pretrained(base_model, **m_kw)
        model.to(device)
    return model, tokenizer, device


def _train_lora(
    *,
    config: dict[str, Any],
    mode: str,
    output_dir: Path,
) -> tuple[dict[str, Any], pd.DataFrame]:
    (
        torch,
        Dataset,
        LoraConfig,
        get_peft_model,
        hf_stack,
        _,
    ) = _safe_import_lora_stack()
    (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
    ) = hf_stack

    base_model = config["base_model"]
    tr_cfg = config["training"]
    ev_cfg = config["evaluation"]
    crit = ev_cfg.get("critical_classes", [])
    prompt_version = _prompt_version_from_config(config)

    train_df, test_df = _load_train_test_dataframes(config)
    specialty_list = _load_specialty_vocab(config, train_df)
    text_column = _text_column_from_config(config)

    if mode == "smoke":
        train_df = train_df.head(min(96, len(train_df)))
        test_df = test_df.head(min(40, len(test_df)))
        epochs = 1
        max_steps = 20
    else:
        epochs = int(tr_cfg.get("num_train_epochs", 2))
        max_steps = -1

    use_cuda = torch.cuda.is_available()
    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    samples_train = _build_lm_samples(
        train_df,
        tokenizer,
        specialty_list=specialty_list,
        prompt_version=prompt_version,
        text_column=text_column,
    )
    ds_train = Dataset.from_list(samples_train)

    m_kw = _model_from_pretrained_kwargs(base_model)
    if use_cuda and tr_cfg.get("load_in_4bit", False):
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=tr_cfg.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_use_double_quant=bool(tr_cfg.get("bnb_4bit_use_double_quant", True)),
            bnb_4bit_compute_dtype=getattr(torch, tr_cfg.get("bnb_4bit_compute_dtype", "float16")),
        )
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            quantization_config=bnb_cfg,
            device_map="auto",
            **m_kw,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(base_model, **m_kw)
        model.to("cpu")

    lora_cfg = LoraConfig(
        r=int(tr_cfg.get("lora_r", 16)),
        lora_alpha=int(tr_cfg.get("lora_alpha", 32)),
        lora_dropout=float(tr_cfg.get("lora_dropout", 0.05)),
        bias=str(tr_cfg.get("bias", "none")),
        task_type=str(tr_cfg.get("task_type", "CAUSAL_LM")),
        target_modules=tr_cfg.get("target_modules"),
    )
    model = get_peft_model(model, lora_cfg)

    max_len = int(tr_cfg.get("max_seq_length", 1024))

    def tok_fn(ex: dict[str, Any]) -> dict[str, Any]:
        enc = tokenizer(
            ex["text"],
            truncation=True,
            max_length=max_len,
            padding="max_length",
        )
        input_ids = enc["input_ids"]
        labels = list(input_ids)
        if ex.get("loss_prefix"):
            pref_ids = tokenizer(
                ex["loss_prefix"],
                truncation=False,
                add_special_tokens=True,
            )["input_ids"]
            m = min(len(pref_ids), len(input_ids))
            if (
                m > 0
                and m < len(input_ids)
                and all(input_ids[j] == pref_ids[j] for j in range(m))
            ):
                for j in range(m):
                    labels[j] = -100
        pad_id = tokenizer.pad_token_id
        if pad_id is not None:
            for j in range(len(labels)):
                if input_ids[j] == pad_id:
                    labels[j] = -100
        enc["labels"] = labels
        return enc

    ds_train = ds_train.map(tok_fn, remove_columns=list(ds_train.column_names))
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    # Checkpoints: full grava no disco; smoke continua leve (sem checkpoint intermedio).
    ckpt_dir = output_dir / "hf_checkpoints"
    save_strat: str = "no"
    save_steps_val: int | None = None
    save_total = int(tr_cfg.get("checkpoint_save_total_limit", 3))
    if mode == "full" and tr_cfg.get("checkpoint_save", True) is not False:
        cks = str(tr_cfg.get("checkpoint_save_strategy", "epoch")).lower().strip()
        if cks == "steps":
            save_strat = "steps"
            save_steps_val = int(tr_cfg.get("checkpoint_save_steps", 200))
        else:
            save_strat = "epoch"

    ta_kwargs: dict[str, Any] = {
        "output_dir": str(ckpt_dir),
        "learning_rate": float(tr_cfg.get("learning_rate", 2e-4)),
        "num_train_epochs": epochs,
        "max_steps": max_steps,
        "per_device_train_batch_size": int(tr_cfg.get("per_device_train_batch_size", 1)),
        "gradient_accumulation_steps": int(tr_cfg.get("gradient_accumulation_steps", 16)),
        "warmup_ratio": float(tr_cfg.get("warmup_ratio", 0.03)),
        "weight_decay": float(tr_cfg.get("weight_decay", 0.0)),
        "lr_scheduler_type": str(tr_cfg.get("lr_scheduler_type", "cosine")),
        "logging_steps": 5,
        "save_strategy": save_strat,
        "fp16": bool(tr_cfg.get("fp16", True) and use_cuda),
        "bf16": False,
        "report_to": [],
        "gradient_checkpointing": bool(tr_cfg.get("gradient_checkpointing", True)),
    }
    if save_strat == "steps":
        ta_kwargs["save_steps"] = int(save_steps_val or 200)
    if save_strat != "no":
        ta_kwargs["save_total_limit"] = save_total
    train_args = TrainingArguments(**ta_kwargs)
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=ds_train,
        data_collator=collator,
    )
    trainer.train()

    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()

    adapter_dir = output_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    model.eval()
    device = "cuda" if use_cuda else "cpu"
    eval_res = _evaluate_generation(
        model=model,
        tokenizer=tokenizer,
        eval_df=test_df,
        critical_classes=crit,
        device=device,
        max_samples=80 if mode == "smoke" else ev_cfg.get("max_eval_samples"),
        specialty_list=specialty_list,
        prompt_version=prompt_version,
        max_input_tokens=int(tr_cfg.get("max_seq_length", 1024)),
        text_column=text_column,
    )
    eval_res.metrics["mode"] = mode
    eval_res.metrics["base_model"] = base_model
    eval_res.metrics["lora_enabled"] = True
    eval_res.metrics["text_column"] = text_column
    return eval_res.metrics, eval_res.predictions_df


def _cpu_vs_gpu(
    *,
    config: dict[str, Any],
    mode: str,
    output_dir: Path,
) -> tuple[dict[str, Any], pd.DataFrame]:
    (
        torch,
        _Dataset,
        _LoraConfig,
        _get_peft_model,
        _hf_stack,
        _,
    ) = _safe_import_lora_stack()
    ev_cfg = config["evaluation"]
    crit = ev_cfg.get("critical_classes", [])
    prompt_version = _prompt_version_from_config(config)

    _, test_df = _load_train_test_dataframes(config)
    specialty_list = _load_specialty_vocab(config, test_df)
    text_column = _text_column_from_config(config)
    if mode == "smoke":
        test_df = test_df.head(min(80, len(test_df)))

    base_model = config["base_model"]
    exp_id = str(config.get("experiment_id", ""))
    tr_cfg = config["training"]

    # Para comparacao operacional do candidato final, tenta carregar o adapter do run full.
    adapter_dir = output_dir.parent / f"{exp_id}_full" / "adapter"
    use_lora = adapter_dir.is_dir()
    metrics_all: dict[str, Any] = {
        "mode": mode,
        "base_model": base_model,
        "lora_enabled": bool(use_lora),
        "lora_adapter_dir": str(adapter_dir) if use_lora else None,
    }
    frames: list[pd.DataFrame] = []

    def _attach_adapter_if_available(model: Any) -> Any:
        if not use_lora:
            return model
        try:
            from peft import PeftModel
        except Exception:
            return model
        return PeftModel.from_pretrained(model, str(adapter_dir))

    # Melhor uso de CPU para inferencia (evita deixar varios nucleos ociosos).
    try:
        cpu_threads = max(1, int((os.cpu_count() or 1) - 1))
        torch.set_num_threads(cpu_threads)
        torch.set_num_interop_threads(min(4, cpu_threads))
    except Exception:
        pass

    # CPU
    model_cpu, tok_cpu, _ = _load_model_tokenizer(base_model=base_model, training_cfg=tr_cfg, device_pref="cpu")
    model_cpu = _attach_adapter_if_available(model_cpu)
    model_cpu.eval()
    max_input = int(tr_cfg.get("max_seq_length", 1024))
    eval_cpu = _evaluate_generation(
        model=model_cpu,
        tokenizer=tok_cpu,
        eval_df=test_df,
        critical_classes=crit,
        device="cpu",
        max_samples=ev_cfg.get("max_eval_samples"),
        specialty_list=specialty_list,
        prompt_version=prompt_version,
        max_input_tokens=max_input,
        text_column=text_column,
    )
    metrics_all["cpu"] = eval_cpu.metrics
    eval_cpu.predictions_df["device"] = "cpu"
    frames.append(eval_cpu.predictions_df)

    # GPU (se disponivel)
    if torch.cuda.is_available():
        model_gpu, tok_gpu, _ = _load_model_tokenizer(base_model=base_model, training_cfg=tr_cfg, device_pref="cuda")
        model_gpu = _attach_adapter_if_available(model_gpu)
        model_gpu.eval()
        eval_gpu = _evaluate_generation(
            model=model_gpu,
            tokenizer=tok_gpu,
            eval_df=test_df,
            critical_classes=crit,
            device="cuda",
            max_samples=ev_cfg.get("max_eval_samples"),
            specialty_list=specialty_list,
            prompt_version=prompt_version,
            max_input_tokens=max_input,
            text_column=text_column,
        )
        metrics_all["gpu"] = eval_gpu.metrics
        eval_gpu.predictions_df["device"] = "gpu"
        frames.append(eval_gpu.predictions_df)
    else:
        metrics_all["gpu"] = {"available": False}

    return metrics_all, pd.concat(frames, ignore_index=True)


def _eval_only_generation(
    *,
    config: dict[str, Any],
    adapter_dir: Path,
    max_eval_samples: int,
    device_pref: str,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Carrega adapter existente e roda apenas avaliacao gerativa (sem treino)."""
    (
        torch,
        _Dataset,
        _LoraConfig,
        _get_peft_model,
        _hf_stack,
        _,
    ) = _safe_import_lora_stack()
    from peft import PeftModel

    ev_cfg = config["evaluation"]
    crit = ev_cfg.get("critical_classes", [])
    prompt_version = _prompt_version_from_config(config)
    base_model = config["base_model"]
    tr_cfg = config["training"]

    _, test_df = _load_train_test_dataframes(config)
    specialty_list = _load_specialty_vocab(config, test_df)
    text_column = _text_column_from_config(config)
    if max_eval_samples <= 0:
        n = len(test_df)
    else:
        n = max(1, min(max_eval_samples, len(test_df)))
        test_df = test_df.head(n)

    model, tokenizer, _dev = _load_model_tokenizer(
        base_model=base_model,
        training_cfg=tr_cfg,
        device_pref=device_pref,
    )
    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"Adapter LoRA nao encontrado: {adapter_dir}")

    model = PeftModel.from_pretrained(model, str(adapter_dir))
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.eval()
    use_cuda = torch.cuda.is_available() and device_pref == "cuda"
    device = "cuda" if use_cuda else "cpu"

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
        text_column=text_column,
    )
    eval_res.metrics["mode"] = "eval_only"
    eval_res.metrics["base_model"] = base_model
    eval_res.metrics["lora_enabled"] = True
    eval_res.metrics["text_column"] = text_column
    eval_res.metrics["adapter_dir"] = str(adapter_dir)
    eval_res.metrics["max_eval_samples"] = int(n)
    eval_res.metrics["n_eval"] = int(len(test_df))
    return eval_res.metrics, eval_res.predictions_df


def _attach_generation_operational_explain(
    pred_df: pd.DataFrame,
    cfg: dict[str, Any],
    *,
    escalate_critical: bool,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    crit = list(cfg.get("evaluation", {}).get("critical_classes", []) or [])
    expl_rows: list[dict[str, Any]] = []
    for pred in pred_df["y_pred"].astype(str).tolist():
        expl_rows.append(
            build_operational_explanation_generation(
                pred,
                critical_classes=crit,
                escalate_critical_to_review=escalate_critical,
            )
        )
    out = pred_df.copy()
    out["operational_explanation_json"] = [json.dumps(r, ensure_ascii=False) for r in expl_rows]
    out["operational_explanation_nl"] = [render_operational_generation_nl(r) for r in expl_rows]
    clinical_nl: list[str] = []
    for i, r in enumerate(expl_rows):
        txt = str(out.iloc[i].get("primary_text", ""))
        sig = extract_clinical_signals(txt)
        clinical_nl.append(
            render_clinical_nl(
                predicted_label=str(r.get("predicted_label", "Sem sugestao")),
                confidence=None,
                signals=sig.get("signals", []),
                red_flags=sig.get("red_flags", []),
                review_recommended=bool(r.get("review_recommended", False)),
                block_for_human_review=bool(r.get("block_for_human_review", False)),
                rationale_hint="Baseado apenas no contexto da solicitacao atual.",
            )
        )
    out["operational_explanation_nl_clinico"] = clinical_nl
    out["block_for_human_review"] = [int(bool(r["block_for_human_review"])) for r in expl_rows]
    out["block_reasons_json"] = [json.dumps(r.get("block_reasons", []), ensure_ascii=False) for r in expl_rows]
    return out, expl_rows


def _generation_operational_summary(expl_rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(expl_rows)
    blocked = sum(1 for r in expl_rows if r.get("block_for_human_review"))
    return {
        "generation_operational_explain": True,
        "generation_operational_blocked_count": int(blocked),
        "generation_operational_blocked_rate": float(blocked / n) if n else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--mode",
        type=str,
        default=None,
        choices=["smoke", "full", "cpu_vs_gpu"],
        help="Obrigatorio salvo quando --eval-only.",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Apenas avaliacao gerativa com adapter existente (sem treino). Use com --max-eval-samples.",
    )
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=None,
        help="Pasta do adapter (padrao: <artifacts>/{experiment_id}_full/adapter).",
    )
    parser.add_argument(
        "--max-eval-samples",
        type=int,
        default=5,
        help="Limite de linhas do holdout em --eval-only (0 = coorte teste completa).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Dispositivo em --eval-only (padrao: cuda se disponivel).",
    )
    parser.add_argument(
        "--run-tag",
        type=str,
        default=None,
        help="Sufixo dos artefatos (ex: eval_only_reeval). Evita sobrescrever run full.",
    )
    parser.add_argument(
        "--operational-explain-generation",
        action="store_true",
        help=(
            "Anexa explicabilidade operacional discreta ao CSV (politica conservadora; "
            "modo gerativo nao tem softmax por especialidade)."
        ),
    )
    parser.add_argument(
        "--no-critical-escalation",
        action="store_true",
        help="Desliga escalonamento obrigatorio quando a classe prevista e critica (mantem so fallback).",
    )
    args = parser.parse_args()

    cfg = _load_json(args.config)
    exp_id = str(cfg.get("experiment_id", args.config.stem))
    out_dir = _ROOT / str(cfg.get("artifacts", {}).get("output_dir", "teleconsultations/processed/experiments/v2_latest_slm_lora"))
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.eval_only:
        adapter_dir = args.adapter_dir
        if adapter_dir is None:
            adapter_dir = out_dir / f"{exp_id}_full" / "adapter"
        if args.run_tag:
            run_tag = f"{exp_id}_{args.run_tag}"
        elif args.max_eval_samples <= 0:
            run_tag = f"{exp_id}_full"
        else:
            run_tag = f"{exp_id}_eval_only_n{args.max_eval_samples}"
    elif args.mode is None:
        parser.error("Informe --mode (smoke|full|cpu_vs_gpu) ou use --eval-only.")
    else:
        run_tag = f"{exp_id}_{args.mode}"

    metrics_path = out_dir / f"{run_tag}_metrics.json"
    pred_path = out_dir / f"{run_tag}_predictions.csv"
    meta_path = out_dir / f"{run_tag}_lora_adapter_metadata.json"

    started = _now_iso()
    if args.eval_only:
        metrics, pred_df = _eval_only_generation(
            config=cfg,
            adapter_dir=adapter_dir,
            max_eval_samples=args.max_eval_samples,
            device_pref=args.device,
        )
    elif args.mode in {"smoke", "full"}:
        metrics, pred_df = _train_lora(config=cfg, mode=args.mode, output_dir=out_dir / run_tag)
    else:
        metrics, pred_df = _cpu_vs_gpu(config=cfg, mode=args.mode, output_dir=out_dir / run_tag)
    finished = _now_iso()

    metrics["started_at"] = started
    metrics["finished_at"] = finished
    metrics["experiment_id"] = exp_id

    if args.operational_explain_generation:
        pred_df, expl_rows = _attach_generation_operational_explain(
            pred_df,
            cfg,
            escalate_critical=not args.no_critical_escalation,
        )
        metrics.update(_generation_operational_summary(expl_rows))

    _write_json(metrics_path, metrics)
    pred_df.to_csv(pred_path, index=False, encoding="utf-8")
    _write_json(
        meta_path,
        {
            "experiment_id": exp_id,
            "mode": ("eval_only" if args.eval_only else args.mode),
            "config_path": str(args.config),
            "base_model": cfg.get("base_model"),
            "training": cfg.get("training", {}),
            "evaluation": cfg.get("evaluation", {}),
            "artifacts": {"metrics": str(metrics_path), "predictions": str(pred_path)},
        },
    )

    print(
        json.dumps(
            {
                "status": "completed",
                "mode": ("eval_only" if args.eval_only else args.mode),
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

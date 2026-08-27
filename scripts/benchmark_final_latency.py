"""Benchmark homogêneo de latência end-to-end dos pipelines do holdout final.

NÃO altera artefatos canônicos, adapters, dissertação nem retreina SLMs.

Uso:
  python scripts/benchmark_final_latency.py --all --repeat 1
  python scripts/benchmark_final_latency.py --pipeline rf
  python scripts/benchmark_final_latency.py --smoke --all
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
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.eval_specialty_base_gguf_holdout import _predict  # noqa: E402
from teleconsultations.slm_benchmark_specialty_prompt import (  # noqa: E402
    PROMPT_VERSION_CHAT_JSON_V3,
    build_chat_messages,
    completion_url_to_chat_url,
    extract_json_object,
)
from teleconsultations.train_lora_hf import (  # noqa: E402
    _eos_token_ids_for_generate,
    _format_eval_prompt,
    _load_model_tokenizer,
    _strip_generation_artifacts,
    _tokenize_eval_inputs,
    _extract_prediction,
)

SPLIT_ID = "split_20260529_193236"
SPLIT_DIR = REPO / "teleconsultations/processed/experiments/cohort_random_holdout" / SPLIT_ID
TEST_CSV = SPLIT_DIR / "cohort_test.csv"
TRAIN_CSV = SPLIT_DIR / "cohort_train.csv"
VOCAB_JSON = SPLIT_DIR / "vocabulario_14_elegiveis.json"
DEFAULT_OUT = (
    REPO / "teleconsultations/processed/experiments/specialty_latency_final_20260818"
)
COMPOSE_FILE = REPO / "docker-compose.slm-benchmark.yml"

RF_HP = {
    "n_estimators": 300,
    "random_state": 42,
    "n_jobs": -1,
    "class_weight": "balanced_subsample",
}
TFIDF_HP = {
    "ngram_range": (1, 2),
    "max_features": 20000,
    "min_df": 2,
    "sublinear_tf": True,
}
EXPECTED_TFIDF_FEATURES = 5292

PIPELINES: dict[str, dict[str, Any]] = {
    "rf": {
        "title": "TF-IDF-only + Random Forest final",
        "runtime": "sklearn",
        "quantization": "none",
        "device": "cpu",
        "family": "rf",
    },
    "qwen7b": {
        "title": "Qwen2.5-7B-Instruct base (GGUF Q4_K_M)",
        "runtime": "llama.cpp HTTP /v1/chat/completions",
        "quantization": "GGUF Q4_K_M",
        "device": "cuda",
        "family": "gguf",
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "slm_model_id": "qwen2.5_7b_q4",
        "gguf_file": "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        "compose_profile": "qwen7b",
        "health_url": "http://127.0.0.1:8084/health",
        "completion_url": "http://127.0.0.1:8084/completion",
        "temperature": 0.0,
        "top_p": 0.95,
        "top_k": 40,
        "max_tokens": 64,
        "force_json_object": True,
        "do_sample": False,
        "timeout_s": 120,
    },
    "qwen3b_lora": {
        "title": "Qwen2.5-3B-Instruct + QLoRA",
        "runtime": "Hugging Face Transformers + PEFT",
        "quantization": "4-bit NF4 (bitsandbytes)",
        "device": "cuda",
        "family": "hf_lora",
        "config": REPO / "configs/lora/specialty_random_holdout/qwen2.5_3b.json",
        "adapter_dir": (
            REPO
            / "teleconsultations/processed/experiments/specialty_lora_random_holdout"
            / "specialty_rh_qwen25_3b_lora_full/adapter"
        ),
        "max_new_tokens": 64,
        "do_sample": False,
        "max_input_tokens": 1024,
    },
    "gemma_lora": {
        "title": "Gemma-2-2B-IT + QLoRA",
        "runtime": "Hugging Face Transformers + PEFT",
        "quantization": "4-bit NF4 (bitsandbytes)",
        "device": "cuda",
        "family": "hf_lora",
        "config": REPO / "configs/lora/specialty_random_holdout/gemma2_2b.json",
        "adapter_dir": (
            REPO
            / "teleconsultations/processed/experiments/specialty_lora_random_holdout"
            / "specialty_rh_gemma2_2b_lora_full/adapter"
        ),
        "max_new_tokens": 64,
        "do_sample": False,
        "max_input_tokens": 1024,
    },
    "phi_lora": {
        "title": "Phi-3.5-mini-instruct + QLoRA",
        "runtime": "Hugging Face Transformers + PEFT",
        "quantization": "4-bit NF4 (bitsandbytes)",
        "device": "cuda",
        "family": "hf_lora",
        "config": REPO / "configs/lora/specialty_random_holdout/phi3.5_mini.json",
        "adapter_dir": (
            REPO
            / "teleconsultations/processed/experiments/specialty_lora_random_holdout"
            / "specialty_rh_phi35_mini_lora_full/adapter"
        ),
        "max_new_tokens": 32,
        "do_sample": False,
        "max_input_tokens": 1024,
        "repetition_penalty": 1.12,
    },
}

CASE_FIELDS = [
    "case_index",
    "case_id",
    "y_true",
    "y_pred",
    "latency_ms",
    "prompt_tokens",
    "generated_tokens",
    "parse_success",
    "error",
    "timestamp",
]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, obj: dict[str, Any]) -> None:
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


def _http_ok(url: str, timeout_s: float = 5.0) -> bool:
    try:
        import requests

        r = requests.get(url, timeout=timeout_s)
        return r.status_code < 500
    except Exception:
        return False


def _docker_compose(args: list[str]) -> None:
    cmd = ["docker", "compose", "-f", str(COMPOSE_FILE), *args]
    proc = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        hint = ""
        low = err.lower()
        if "pipe" in low or "dockerdesktop" in low or "error during connect" in low:
            hint = (
                " Docker Desktop parece parado. Inicie o Docker e, se o servidor "
                "já existir, use --no-start-gguf-server."
            )
        raise RuntimeError(f"docker compose falhou ({proc.returncode}): {err}{hint}")


def ensure_gguf_server(*, start: bool, logger: logging.Logger) -> tuple[float, bool]:
    """Return (model_load_time_s, started_by_this_process)."""
    spec = PIPELINES["qwen7b"]
    if _http_ok(spec["health_url"]):
        logger.info("Servidor GGUF já saudável em %s", spec["health_url"])
        return 0.0, False
    if not start:
        raise RuntimeError(
            f"Servidor llama.cpp não responde em {spec['health_url']}. "
            "Suba com: docker compose -f docker-compose.slm-benchmark.yml --profile qwen7b up -d"
        )
    logger.info("Subindo docker compose profile qwen7b...")
    t0 = time.perf_counter()
    _docker_compose(["--profile", spec["compose_profile"], "up", "-d"])
    deadline = time.time() + 480
    while time.time() < deadline:
        if _http_ok(spec["health_url"]):
            load_s = time.perf_counter() - t0
            logger.info("GGUF health OK em %.1fs", load_s)
            return load_s, True
        time.sleep(3)
    raise RuntimeError("Servidor Qwen 7B GGUF não ficou saudável em 8 minutos.")


def stop_gguf_server(logger: logging.Logger) -> float:
    t0 = time.perf_counter()
    try:
        _docker_compose(["--profile", "qwen7b", "down"])
    except Exception as exc:
        logger.warning("Falha ao derrubar GGUF: %s", exc)
    elapsed = time.perf_counter() - t0
    time.sleep(2)
    return elapsed


def cleanup_cuda(model: Any = None) -> float:
    t0 = time.perf_counter()
    try:
        del model
    except Exception:
        pass
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            torch.cuda.synchronize()
    except Exception:
        pass
    gc.collect()
    return time.perf_counter() - t0


def load_holdout(max_eval_samples: int) -> tuple[pd.DataFrame, list[str]]:
    if not TEST_CSV.is_file():
        raise FileNotFoundError(f"cohort_test.csv não encontrado: {TEST_CSV}")
    test_df = pd.read_csv(TEST_CSV, encoding="utf-8")
    vocab = json.loads(VOCAB_JSON.read_text(encoding="utf-8"))
    if len(test_df) != 1315:
        raise ValueError(f"Holdout inesperado: n={len(test_df)} (esperado 1315)")
    if "case_id" not in test_df.columns:
        raise ValueError("cohort_test.csv sem case_id")
    if max_eval_samples > 0:
        test_df = test_df.head(int(max_eval_samples)).copy()
    return test_df.reset_index(drop=True), list(vocab)


def run_dir_for(out_root: Path, pipeline: str, repeat: int) -> Path:
    return out_root / pipeline / f"repeat_{repeat}"


def read_status(run_dir: Path) -> str:
    p = run_dir / "STATUS"
    if not p.is_file():
        return ""
    return p.read_text(encoding="utf-8").strip().upper()


def write_status(run_dir: Path, status: str) -> None:
    (run_dir / "STATUS").write_text(status + "\n", encoding="utf-8")


def load_existing_cases(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    df = pd.read_csv(path, encoding="utf-8")
    return df.to_dict(orient="records")


def save_cases(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CASE_FIELDS, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in CASE_FIELDS})


def setup_logger(run_dir: Path, pipeline: str) -> logging.Logger:
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"latency.{pipeline}.{run_dir.name}")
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


def call_llama_cpp_chat_with_usage(
    *,
    completion_url: str,
    messages: list[dict[str, str]],
    timeout_s: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    force_json_object: bool,
) -> tuple[str, bool, int | None, int | None]:
    """Mesmo payload de call_llama_cpp_chat, com usage quando o servidor devolve."""
    import requests

    chat_url = completion_url_to_chat_url(completion_url)
    payload: dict[str, Any] = {
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if top_k > 0:
        payload["top_k"] = top_k
    if force_json_object:
        payload["response_format"] = {"type": "json_object"}

    timed_out = False
    prompt_tokens = None
    gen_tokens = None
    try:
        resp = requests.post(chat_url, json=payload, timeout=timeout_s)
        resp.raise_for_status()
        data = resp.json()
        content = ""
        choices = data.get("choices") or []
        if choices:
            msg = choices[0].get("message") or {}
            content = str(msg.get("content") or "")
            if not content.strip():
                content = str(choices[0].get("text") or "")
        usage = data.get("usage") or {}
        if usage.get("prompt_tokens") is not None:
            prompt_tokens = int(usage["prompt_tokens"])
        if usage.get("completion_tokens") is not None:
            gen_tokens = int(usage["completion_tokens"])
    except requests.Timeout:
        timed_out = True
        content = "REQUEST_TIMEOUT"
    except requests.RequestException as exc:
        content = f"REQUEST_ERROR: {exc}"
    return content, timed_out, prompt_tokens, gen_tokens


class RfRunner:
    def __init__(self, cache_path: Path, logger: logging.Logger):
        self.cache_path = cache_path
        self.logger = logger
        self.vec = None
        self.clf = None
        self.le = None
        self.load_s = 0.0

    def load(self) -> float:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.feature_extraction import text as sk_text
        from sklearn.preprocessing import LabelEncoder

        t0 = time.perf_counter()
        if self.cache_path.is_file():
            import joblib

            blob = joblib.load(self.cache_path)
            self.vec, self.clf, self.le = blob["vec"], blob["clf"], blob["le"]
            n_feat = int(len(self.vec.get_feature_names_out()))
            if n_feat != EXPECTED_TFIDF_FEATURES:
                raise ValueError(
                    f"Cache RF com {n_feat} features TF-IDF; esperado {EXPECTED_TFIDF_FEATURES}"
                )
            self.load_s = time.perf_counter() - t0
            self.logger.info("RF reconstruído carregado do cache em %.2fs", self.load_s)
            return self.load_s

        train_df = pd.read_csv(TRAIN_CSV, encoding="utf-8")
        self.le = LabelEncoder()
        y_train = self.le.fit_transform(train_df["specialty_label"].astype(str))
        self.vec = sk_text.TfidfVectorizer(**TFIDF_HP)
        x_train = self.vec.fit_transform(train_df["primary_text"].astype(str))
        n_feat = int(x_train.shape[1])
        if n_feat != EXPECTED_TFIDF_FEATURES:
            raise ValueError(
                f"TF-IDF reconstruído com {n_feat} features; esperado {EXPECTED_TFIDF_FEATURES}. "
                "Abortando para não medir um RF diferente do baseline canônico."
            )
        self.clf = RandomForestClassifier(**RF_HP)
        self.clf.fit(x_train, y_train)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        import joblib

        joblib.dump({"vec": self.vec, "clf": self.clf, "le": self.le}, self.cache_path)
        self.load_s = time.perf_counter() - t0
        self.logger.info(
            "RF reconstruído (fit no train 350) em %.2fs; cache=%s",
            self.load_s,
            self.cache_path,
        )
        return self.load_s

    def infer(self, text: str) -> tuple[str, float, bool, str, int | None, int | None]:
        t0 = time.perf_counter()
        x = self.vec.transform([text])
        pred_idx = int(self.clf.predict(x)[0])
        y_pred = str(self.le.inverse_transform([pred_idx])[0])
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return y_pred, latency_ms, True, "", None, None

    def close(self) -> float:
        self.vec = None
        self.clf = None
        self.le = None
        return 0.0


class GgufRunner:
    def __init__(self, spec: dict[str, Any], specialty_list: list[str], logger: logging.Logger):
        self.spec = spec
        self.specialty_list = specialty_list
        self.known = set(specialty_list)
        self.logger = logger
        self.load_s = 0.0
        self.started_here = False

    def load(self, *, start_server: bool) -> float:
        self.load_s, self.started_here = ensure_gguf_server(
            start=start_server, logger=self.logger
        )
        return self.load_s

    def infer(self, text: str) -> tuple[str, float, bool, str, int | None, int | None]:
        t0 = time.perf_counter()
        error = ""
        parse_ok = False
        prompt_tokens = None
        gen_tokens = None
        y_pred = "Sem sugestao"
        try:
            messages = build_chat_messages(
                primary_text=text,
                specialty_list=self.specialty_list,
                prompt_version=PROMPT_VERSION_CHAT_JSON_V3,
                model_id=self.spec["model_id"],
            )
            content, timed_out, prompt_tokens, gen_tokens = call_llama_cpp_chat_with_usage(
                completion_url=self.spec["completion_url"],
                messages=messages,
                timeout_s=int(self.spec["timeout_s"]),
                max_tokens=int(self.spec["max_tokens"]),
                temperature=float(self.spec["temperature"]),
                top_p=float(self.spec["top_p"]),
                top_k=int(self.spec["top_k"]),
                force_json_object=bool(self.spec["force_json_object"]),
            )
            parse_ok, _ = extract_json_object(content)
            y_pred = _predict(content, self.known)
            if timed_out or str(content).startswith("REQUEST_"):
                error = content
                y_pred = "Sem sugestao"
                parse_ok = False
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            y_pred = "Sem sugestao"
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return y_pred, latency_ms, parse_ok, error, prompt_tokens, gen_tokens

    def close(self, *, stop_server: bool) -> float:
        if stop_server and self.started_here:
            return stop_gguf_server(self.logger)
        return 0.0


class HfLoraRunner:
    def __init__(self, spec: dict[str, Any], specialty_list: list[str], logger: logging.Logger):
        self.spec = spec
        self.specialty_list = specialty_list
        self.known = set(specialty_list)
        self.logger = logger
        self.model = None
        self.tokenizer = None
        self.device = "cuda"
        self.load_s = 0.0
        self.cfg: dict[str, Any] = {}

    def load(self) -> float:
        adapter_dir = Path(self.spec["adapter_dir"])
        if not adapter_dir.is_dir():
            raise FileNotFoundError(f"Adapter QLoRA não encontrado: {adapter_dir}")
        self.cfg = json.loads(Path(self.spec["config"]).read_text(encoding="utf-8"))
        from peft import PeftModel

        t0 = time.perf_counter()
        model, tokenizer, device = _load_model_tokenizer(
            base_model=self.cfg["base_model"],
            training_cfg=self.cfg["training"],
            device_pref="cuda",
        )
        model = PeftModel.from_pretrained(model, str(adapter_dir))
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        model.eval()
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.load_s = time.perf_counter() - t0
        self.logger.info(
            "HF+PEFT carregado (%s) em %.2fs device=%s",
            self.cfg["base_model"],
            self.load_s,
            device,
        )
        return self.load_s

    def infer(self, text: str) -> tuple[str, float, bool, str, int | None, int | None]:
        t0 = time.perf_counter()
        error = ""
        parse_ok = False
        prompt_tokens = None
        gen_tokens = None
        y_pred = "Sem sugestao"
        try:
            tokenizer = self.tokenizer
            is_phi = "phi" in str(getattr(tokenizer, "name_or_path", "")).lower()
            max_new = int(self.spec["max_new_tokens"])
            prompt = _format_eval_prompt(
                tokenizer,
                text,
                specialty_list=self.specialty_list,
                prompt_version=PROMPT_VERSION_CHAT_JSON_V3,
            )
            inputs = _tokenize_eval_inputs(
                tokenizer,
                prompt,
                max_input_tokens=int(self.spec["max_input_tokens"]),
                device=self.device,
            )
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new,
                "do_sample": False,
                "pad_token_id": tokenizer.eos_token_id,
                "eos_token_id": _eos_token_ids_for_generate(tokenizer),
                "use_cache": True if not is_phi else True,
            }
            if is_phi:
                gen_kwargs["use_cache"] = True
                gen_kwargs["repetition_penalty"] = float(
                    self.spec.get("repetition_penalty", 1.12)
                )
            out = self.model.generate(**inputs, **gen_kwargs)
            input_len = int(inputs["input_ids"].shape[1])
            gen_ids = out[0][input_len:]
            prompt_tokens = input_len
            gen_tokens = int(gen_ids.shape[0])
            gen = _strip_generation_artifacts(
                tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            )
            parse_ok, _ = extract_json_object(gen)
            y_pred = (
                _extract_prediction(gen, self.known, prompt_version=PROMPT_VERSION_CHAT_JSON_V3)
                if gen
                else "Sem sugestao"
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            y_pred = "Sem sugestao"
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return y_pred, latency_ms, parse_ok, error, prompt_tokens, gen_tokens

    def close(self) -> float:
        unload_s = cleanup_cuda(self.model)
        self.model = None
        self.tokenizer = None
        return unload_s


def build_runner(
    pipeline: str,
    spec: dict[str, Any],
    specialty_list: list[str],
    out_root: Path,
    logger: logging.Logger,
):
    if spec["family"] == "rf":
        cache = out_root / "_cache" / "tfidf_rf_reconstructed.joblib"
        return RfRunner(cache, logger)
    if spec["family"] == "gguf":
        return GgufRunner(spec, specialty_list, logger)
    if spec["family"] == "hf_lora":
        return HfLoraRunner(spec, specialty_list, logger)
    raise ValueError(pipeline)


def refresh_summary(out_root: Path) -> Path:
    rows: list[dict[str, Any]] = []
    for pipeline, spec in PIPELINES.items():
        pdir = out_root / pipeline
        if not pdir.is_dir():
            continue
        for rpt in sorted(pdir.glob("repeat_*")):
            metrics_path = rpt / "metrics.json"
            if not metrics_path.is_file():
                continue
            m = json.loads(metrics_path.read_text(encoding="utf-8"))
            if m.get("status") != "completed":
                continue
            rows.append(
                {
                    "pipeline": pipeline,
                    "repeat": m.get("repeat"),
                    "n": m.get("n"),
                    "mean_ms": m.get("mean_ms"),
                    "std_ms": m.get("std_ms"),
                    "p50_ms": m.get("p50_ms"),
                    "p90_ms": m.get("p90_ms"),
                    "p95_ms": m.get("p95_ms"),
                    "p99_ms": m.get("p99_ms"),
                    "min_ms": m.get("min_ms"),
                    "max_ms": m.get("max_ms"),
                    "throughput_cases_per_s": m.get("throughput_cases_per_s"),
                    "model_load_time_s": m.get("model_load_time_s"),
                    "runtime": spec["runtime"],
                    "quantization": spec["quantization"],
                    "device": spec["device"],
                }
            )
    out = out_root / "latency_summary.csv"
    if rows:
        pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8")
    elif not out.is_file():
        pd.DataFrame(
            columns=[
                "pipeline",
                "repeat",
                "n",
                "mean_ms",
                "std_ms",
                "p50_ms",
                "p90_ms",
                "p95_ms",
                "p99_ms",
                "min_ms",
                "max_ms",
                "throughput_cases_per_s",
                "model_load_time_s",
                "runtime",
                "quantization",
                "device",
            ]
        ).to_csv(out, index=False, encoding="utf-8")
    return out


def run_one(
    *,
    pipeline: str,
    repeat: int,
    test_df: pd.DataFrame,
    specialty_list: list[str],
    out_root: Path,
    warmup: int,
    resume: bool,
    force: bool,
    start_gguf: bool,
    stop_gguf: bool,
) -> dict[str, Any]:
    spec = PIPELINES[pipeline]
    run_dir = run_dir_for(out_root, pipeline, repeat)
    run_dir.mkdir(parents=True, exist_ok=True)
    status = read_status(run_dir)
    cases_path = run_dir / "cases.csv"
    if status == "COMPLETED" and not force:
        if resume:
            logging.getLogger("latency").info(
                "%s repeat_%s já COMPLETED; pulando.", pipeline, repeat
            )
            return json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        raise SystemExit(
            f"{run_dir} já está COMPLETED. Use --resume para pular ou --force para refazer."
        )

    logger = setup_logger(run_dir, pipeline)
    incomplete = status in {"RUNNING", "FAILED"} and cases_path.is_file()
    auto_resume = bool(resume or incomplete) and not force
    rows = load_existing_cases(cases_path) if auto_resume else []
    done_idx = {int(r["case_index"]) for r in rows}
    if force:
        rows = []
        done_idx = set()
    elif rows:
        logger.info("Retomando %s casos já gravados em %s", len(rows), cases_path.name)

    write_status(run_dir, "RUNNING")
    vram_after_load = None
    vram_peak = None
    rss_after_load = None
    runner = build_runner(pipeline, spec, specialty_list, out_root, logger)
    unload_s = 0.0
    started = _now_iso()
    try:
        if spec["family"] == "gguf":
            load_s = runner.load(start_server=start_gguf)
        else:
            load_s = runner.load()
        mem = _nvidia_mem_mb()
        vram_after_load = mem["vram_used_mb"]
        vram_peak = vram_after_load
        rss_after_load = _rss_mb()

        n_total = len(test_df)
        n_warm = min(int(warmup), n_total)
        if done_idx:
            logger.info(
                "Resume: %s casos já salvos; warmup curto de GPU se aplicável.",
                len(done_idx),
            )
            n_warm = min(n_warm, 3) if spec["family"] != "rf" else 0

        logger.info("Warm-up: %s casos (não entram nas estatísticas)", n_warm)
        for i in range(n_warm):
            text = str(test_df.iloc[i]["primary_text"])
            runner.infer(text)

        log_every = max(1, min(50, n_total // 10 or 1))
        for i, row in test_df.iterrows():
            case_index = int(i)
            if case_index in done_idx:
                continue
            text = str(row["primary_text"])
            y_true = str(row["specialty_label"])
            case_id = str(row["case_id"])
            y_pred, latency_ms, parse_ok, error, ptok, gtok = runner.infer(text)
            rec = {
                "case_index": case_index,
                "case_id": case_id,
                "y_true": y_true,
                "y_pred": y_pred,
                "latency_ms": float(latency_ms),
                "prompt_tokens": "" if ptok is None else int(ptok),
                "generated_tokens": "" if gtok is None else int(gtok),
                "parse_success": bool(parse_ok),
                "error": error,
                "timestamp": _now_iso(),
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
                    "[%s] %s/%s lat_ms=%.1f pred=%r",
                    pipeline,
                    n_done,
                    n_total,
                    latency_ms,
                    y_pred,
                )
        lat = [float(r["latency_ms"]) for r in rows]
        stats = _stats_from_latencies(lat)
        finished = _now_iso()
        metrics = {
            "status": "completed",
            "pipeline": pipeline,
            "title": spec["title"],
            "repeat": repeat,
            "cohort_split_id": SPLIT_ID,
            "test_csv": str(TEST_CSV),
            "n_holdout_full": 1315,
            "case_id_source": "cohort_test.csv row order (case_id column)",
            "warmup_cases": n_warm,
            "warmup_excluded_from_stats": True,
            "runtime": spec["runtime"],
            "quantization": spec["quantization"],
            "device": spec["device"],
            "prompt_version": PROMPT_VERSION_CHAT_JSON_V3,
            "model_load_time_s": float(load_s),
            "model_unload_time_s": None,
            "vram_after_load_mb": vram_after_load,
            "vram_peak_mb": vram_peak,
            "rss_after_load_mb": rss_after_load,
            "started_at": started,
            "finished_at": finished,
            **stats,
            "generation": {
                k: spec[k]
                for k in (
                    "temperature",
                    "top_p",
                    "top_k",
                    "max_tokens",
                    "max_new_tokens",
                    "do_sample",
                    "force_json_object",
                    "timeout_s",
                    "repetition_penalty",
                    "max_input_tokens",
                )
                if k in spec
            },
        }
        if spec["family"] == "hf_lora":
            metrics["base_model"] = json.loads(Path(spec["config"]).read_text(encoding="utf-8"))[
                "base_model"
            ]
            metrics["adapter_dir"] = str(spec["adapter_dir"])
        if spec["family"] == "gguf":
            metrics["gguf_file"] = spec["gguf_file"]
            metrics["completion_url"] = spec["completion_url"]
        if spec["family"] == "rf":
            metrics["rf_note"] = (
                "Não há pickle canônico em tfidf_rf_final/; o classificador é reconstruído "
                "com os mesmos hiperparâmetros e cohort_train.csv (random_state=42). "
                "Fit não entra em latency_ms."
            )
            metrics["tfidf"] = TFIDF_HP
            metrics["random_forest"] = RF_HP
        _write_json(run_dir / "metrics.json", metrics)
        write_status(run_dir, "COMPLETED")
        logger.info("Concluído %s repeat_%s n=%s p50=%.1f", pipeline, repeat, stats["n"], stats["p50_ms"])
    except Exception:
        logger.exception("Falha em %s repeat_%s", pipeline, repeat)
        write_status(run_dir, "FAILED")
        raise
    finally:
        try:
            if spec["family"] == "gguf":
                unload_s = runner.close(stop_server=stop_gguf)
            else:
                unload_s = runner.close()
        except Exception:
            logger.exception("Cleanup falhou")
            unload_s = 0.0
        metrics_path = run_dir / "metrics.json"
        if metrics_path.is_file():
            m = json.loads(metrics_path.read_text(encoding="utf-8"))
            m["model_unload_time_s"] = float(unload_s)
            _write_json(metrics_path, m)
    return json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pipeline", choices=list(PIPELINES), default=None)
    p.add_argument("--all", action="store_true")
    p.add_argument("--repeat", type=int, default=1, choices=[1, 2, 3])
    p.add_argument("--resume", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--max-eval-samples", type=int, default=0)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--smoke", action="store_true", help="3 casos + warmup 1; grava em out-dir/smoke")
    p.add_argument("--start-gguf-server", action="store_true", default=True)
    p.add_argument("--no-start-gguf-server", action="store_false", dest="start_gguf_server")
    p.add_argument(
        "--stop-gguf-after",
        action="store_true",
        default=True,
        help="Derruba o container qwen7b após o pipeline GGUF (libera VRAM para HF).",
    )
    p.add_argument("--no-stop-gguf-after", action="store_false", dest="stop_gguf_after")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke:
        args.max_eval_samples = 3 if args.max_eval_samples <= 0 else args.max_eval_samples
        args.warmup = 1
        args.out_dir = Path(args.out_dir) / "smoke"
    if not args.all and not args.pipeline:
        raise SystemExit("Informe --pipeline NOME ou --all")
    names = list(PIPELINES) if args.all else [args.pipeline]
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    test_df, vocab = load_holdout(args.max_eval_samples)
    print(
        f"[latency] split={SPLIT_ID} n={len(test_df)} warmup={args.warmup} "
        f"repeat={args.repeat} pipelines={names} out={out_root}",
        flush=True,
    )

    failures: list[str] = []
    for name in names:
        spec = PIPELINES[name]
        stop_gguf = bool(args.stop_gguf_after) if spec["family"] == "gguf" else False
        if spec["family"] == "hf_lora" and _http_ok(PIPELINES["qwen7b"]["health_url"]):
            print("[latency] Derrubando GGUF residual antes do pipeline HF...", flush=True)
            stop_gguf_server(logging.getLogger("latency.pre_hf"))
            cleanup_cuda()
        try:
            run_one(
                pipeline=name,
                repeat=int(args.repeat),
                test_df=test_df,
                specialty_list=vocab,
                out_root=out_root,
                warmup=int(args.warmup),
                resume=bool(args.resume),
                force=bool(args.force),
                start_gguf=bool(args.start_gguf_server),
                stop_gguf=stop_gguf,
            )
        except Exception as exc:
            failures.append(f"{name}: {exc}")
            print(f"[latency] PIPELINE FALHOU {name}: {exc}", flush=True)
            cleanup_cuda()
            continue
        if spec["family"] != "rf":
            cleanup_cuda()
            time.sleep(1)

    summary = refresh_summary(out_root)
    print(f"[latency] summary={summary}", flush=True)
    if failures:
        print("[latency] pipelines com falha:", flush=True)
        for item in failures:
            print(f"  - {item}", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()

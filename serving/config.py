"""Environment-based configuration for the serving application."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

_SERVING_DIR = Path(__file__).resolve().parent
_DEFAULT_VOCAB = _SERVING_DIR / "vocab" / "vocabulario_14_elegiveis.json"

# Default matches docker-compose.slm-benchmark.yml profile qwen7b
DEFAULT_LLAMA_URL = "http://127.0.0.1:8084/completion"
DEFAULT_MODEL_ID = "qwen2.5_7b_q4"
DEFAULT_TIMEOUT_S = 120
# HF id used only for chat-template role shaping (Qwen keeps system+user).
DEFAULT_CHAT_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_MAX_TOKENS = 64
DEFAULT_TEMPERATURE = 0.0
DEFAULT_TOP_P = 0.95
DEFAULT_TOP_K = 40


@dataclass(frozen=True)
class ServingSettings:
    llama_url: str
    model_id: str
    vocab_path: Path
    timeout_s: int
    chat_model_id: str
    max_tokens: int
    temperature: float
    top_p: float
    top_k: int
    force_json_object: bool = True

    def specialty_list(self) -> list[str]:
        data = json.loads(self.vocab_path.read_text(encoding="utf-8"))
        if not isinstance(data, list) or not data:
            raise ValueError(f"Vocab must be a non-empty JSON list: {self.vocab_path}")
        return [str(x) for x in data]


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


@lru_cache(maxsize=1)
def get_settings() -> ServingSettings:
    vocab = Path(os.getenv("VOCAB_PATH", str(_DEFAULT_VOCAB))).expanduser().resolve()
    return ServingSettings(
        llama_url=os.getenv("LLAMA_URL", DEFAULT_LLAMA_URL).rstrip("/"),
        model_id=os.getenv("MODEL_ID", DEFAULT_MODEL_ID),
        vocab_path=vocab,
        timeout_s=_env_int("INFERENCE_TIMEOUT_S", DEFAULT_TIMEOUT_S),
        chat_model_id=os.getenv("CHAT_MODEL_ID", DEFAULT_CHAT_MODEL_ID),
        max_tokens=_env_int("MAX_TOKENS", DEFAULT_MAX_TOKENS),
        temperature=_env_float("TEMPERATURE", DEFAULT_TEMPERATURE),
        top_p=_env_float("TOP_P", DEFAULT_TOP_P),
        top_k=_env_int("TOP_K", DEFAULT_TOP_K),
        force_json_object=os.getenv("FORCE_JSON_OBJECT", "1") not in ("0", "false", "False"),
    )


def clear_settings_cache() -> None:
    get_settings.cache_clear()

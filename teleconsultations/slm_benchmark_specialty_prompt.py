"""
Prompt e envelope de chat para benchmark SLM de especialidade.

Terminologia:
- **Conteudo do prompt**: instrucoes + lista fechada (19) + texto clinico — unico para todos os SLMs.
- **Envelope (wrapper)**: formatacao de turnos system/user/assistant que cada backbone instruct espera.
  Na pratica usamos `POST /v1/chat/completions` e o llama.cpp aplica o chat template embutido no GGUF
  (Gemma, Qwen, Phi, Llama, TinyLlama), sem duplicar tokens manualmente por modelo.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

import requests

PROMPT_VERSION = "specialty_chat_json_v3"
ENVELOPE_KIND = "gguf_native_chat_template"

# Versoes de prompt suportadas
PROMPT_VERSION_CHAT_V2 = "specialty_chat_v2"
PROMPT_VERSION_CHAT_JSON_V3 = "specialty_chat_json_v3"
PROMPT_VERSION_PLAIN_V1 = "specialty_plain_v1"

_SYSTEM_RULES_V2 = """\
Voce e um assistente de apoio a regulacao em telessaude no Brasil.
Tarefa: classificar a solicitacao clinica em exatamente UMA especialidade da lista abaixo.

Regras de saida:
- Responda com UMA unica linha contendo somente o nome exato da especialidade (copie da lista).
- Nao use JSON, markdown, codigo, aspas, explicacoes nem texto adicional.
- Se o texto for insuficiente ou nenhuma especialidade for adequada, responda exatamente: Sem sugestao\
"""

_SYSTEM_RULES_JSON_V3 = """\
Voce e um assistente de apoio a regulacao em telessaude no Brasil.
Tarefa: classificar a solicitacao clinica em exatamente UMA especialidade da lista abaixo.

Regras de saida (obrigatorio):
- Responda APENAS com um objeto JSON valido, sem markdown, sem texto antes ou depois.
- Use exatamente o formato: {"specialty": "<valor>"}
- O valor de "specialty" deve ser o nome EXATO de UMA especialidade da lista (copie da lista).
- Se nao houver certeza, texto insuficiente ou nenhuma especialidade adequada, use abstencao
  SOMENTE assim: {"specialty": ""}
- Nao use "Sem sugestao", listas vazias nem outros valores para abstencao.
- Nao inclua outros campos no JSON.\
"""

_USER_PREFIX = "Texto clinico:\n"


def cap_clinical_text(text: str, max_chars: int = 8000) -> str:
    s = str(text).strip()
    if len(s) <= max_chars:
        return s
    return s[: max_chars - 30] + "\n[... texto truncado ...]"


def format_specialty_list(specialty_list: list[str]) -> str:
    return "\n".join(f"- {name}" for name in specialty_list)


def build_system_content(specialty_list: list[str], *, prompt_version: str = PROMPT_VERSION) -> str:
    if prompt_version == PROMPT_VERSION_CHAT_JSON_V3:
        rules = _SYSTEM_RULES_JSON_V3
    else:
        rules = _SYSTEM_RULES_V2
    return f"{rules}\n\nEspecialidades permitidas (escolha somente uma):\n{format_specialty_list(specialty_list)}"


def build_user_content(primary_text: str) -> str:
    return f"{_USER_PREFIX}{cap_clinical_text(primary_text)}"


def model_id_disallows_system_role(model_id: str) -> bool:
    """Gemma 2 HF chat template nao aceita role system."""
    return "gemma" in str(model_id or "").lower()


def build_chat_messages(
    *,
    primary_text: str,
    specialty_list: list[str],
    prompt_version: str = PROMPT_VERSION,
    model_id: str | None = None,
) -> list[dict[str, str]]:
    """Mensagens OpenAI-compat; Gemma recebe instrucoes no turno user."""
    system = build_system_content(specialty_list, prompt_version=prompt_version)
    user = build_user_content(primary_text)
    if model_id and model_id_disallows_system_role(model_id):
        return [{"role": "user", "content": f"{system}\n\n{user}"}]
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def completion_url_to_chat_url(completion_url: str) -> str:
    """Converte URL legada `/completion` em `/v1/chat/completions`."""
    base = str(completion_url).rstrip("/")
    if base.endswith("/completion"):
        base = base[: -len("/completion")]
    return f"{base}/v1/chat/completions"


def infer_chat_template_family(model_id: str) -> str:
    """Rotulo documental da familia de template (espelha o GGUF carregado no container)."""
    mid = model_id.lower()
    if "gemma" in mid:
        return "gemma2"
    if "qwen" in mid:
        return "qwen2"
    if "phi" in mid:
        return "phi3"
    if "mistral" in mid:
        return "mistral"
    if "llama" in mid:
        return "llama3"
    if "tinyllama" in mid:
        return "tinyllama_zephyr"
    return "unknown"


def strip_specialty_output(text: str) -> str:
    """Limpa artefatos de chat antes do extrator de rotulo."""
    t = str(text or "")
    t = re.sub(r"<\|[^|]+\|>", " ", t)
    t = re.sub(r"<\|endoftext\|>", " ", t, flags=re.IGNORECASE)
    t = re.sub(r"<start_of_turn>|</start_of_turn>|<end_of_turn>", " ", t, flags=re.IGNORECASE)
    t = re.sub(r"```[\w]*", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    lines = [ln.strip(" .,:;\"'`-") for ln in t.splitlines() if ln.strip()]
    if lines:
        return lines[-1] if len(lines) == 1 else lines[0]
    return t


def extract_json_object(content: str) -> tuple[bool, dict[str, Any] | None]:
    """Extrai o primeiro objeto JSON de uma resposta (com ou sem cercas markdown)."""
    s = str(content or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```[\w]*\s*", "", s)
        s = re.sub(r"\s*```\s*$", "", s).strip()
    if s.startswith("{") and s.endswith("}"):
        chunk = s
    else:
        start = s.find("{")
        if start == -1:
            return False, None
        depth = 0
        in_str = False
        escape = False
        chunk = None
        for i in range(start, len(s)):
            ch = s[i]
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    chunk = s[start : i + 1]
                    break
        if not chunk:
            return False, None
    try:
        obj = json.loads(chunk)
    except json.JSONDecodeError:
        return False, None
    if not isinstance(obj, dict):
        return False, None
    return True, obj


def is_json_abstention_value(raw: Any) -> bool:
    """Abstencao no protocolo JSON v3: apenas string vazia."""
    return isinstance(raw, str) and raw == ""


def coerce_specialty_field(raw: Any) -> str:
    """Normaliza specialty do JSON: '' (abstencao) ou nome da especialidade."""
    if is_json_abstention_value(raw):
        return ""
    if not isinstance(raw, str):
        return str(raw).strip() if raw is not None else ""
    return raw.strip()


def call_llama_cpp_chat(
    *,
    completion_url: str,
    messages: list[dict[str, str]],
    timeout_s: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    force_json_object: bool = False,
) -> tuple[str, float, bool]:
    """
    Inferencia via chat completions (envelope nativo do GGUF no llama.cpp).

    Returns: (content, latency_ms, timed_out)
    """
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

    t0 = time.perf_counter()
    timed_out = False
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
    except requests.Timeout:
        timed_out = True
        content = "REQUEST_TIMEOUT"
    except requests.RequestException as exc:
        content = f"REQUEST_ERROR: {exc}"
    elapsed = (time.perf_counter() - t0) * 1000.0
    return content, elapsed, timed_out


# --- Legado: prompt plano v1 (sem envelope de chat) ---------------------------------

PROMPT_TEMPLATE_V1 = """Voce e um assistente de apoio a regulacao em telessaude.
Classifique a solicitacao clinica em UMA das especialidades medicas permitidas.
Responda apenas com um JSON valido no formato {{"specialty": "<nome da lista>"}}.
Se nao houver certeza, use abstencao SOMENTE assim: {{"specialty": ""}}.

Especialidades permitidas:
{specialty_list}

Texto clinico:
{primary_text}

JSON:"""


def build_prompt_v1_plain(primary_text: str, specialty_list: list[str]) -> str:
    listing = format_specialty_list(specialty_list)
    return PROMPT_TEMPLATE_V1.format(specialty_list=listing, primary_text=cap_clinical_text(primary_text))

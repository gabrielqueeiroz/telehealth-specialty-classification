"""Generation config and strict output schema (no gold)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from rag.generation.policy import POLICY_MODES
from rag.generation.serialize import SERIALIZATIONS, SERIALIZATION_V3_FULL

DEFAULT_GENERATION_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"

SCHEMA_OBSERVATIONS_V1 = "observations_v1"
SCHEMA_COMPACT_ISSUES_V3 = "compact_issues_v3"

ASSESSMENT_VALUES = frozenset({"sufficient", "needs_review", "insufficient_evidence"})
STATUS_VALUES = frozenset({"present", "missing", "unclear", "structural_issue"})
CATEGORY_VALUES = frozenset(
    {
        "principal_question",
        "case_information",
        "exam_field",
        "hypothesis_field",
        "treatment_field",
        "focus_or_scope",
        "request_format",
        "telerregulation",
        "information_model",
        "other",
    }
)
ALLOWED_TOP_LEVEL = frozenset(
    {"assessment", "observations", "well_supported_elements", "limitations"}
)
ALLOWED_TOP_LEVEL_V3 = frozenset({"assessment", "issues", "limitations"})
ISSUE_TYPES_V3 = frozenset({"missing", "unclear", "structural"})
ISSUE_FIELDS_V3 = frozenset(
    {
        "doubts",
        "casedescription",
        "clinicalexam",
        "diagnostichypothesis",
        "medicalprescription",
        "focus_or_scope",
        "request_format",
        "telerregulation",
        "information_model",
    }
)
CITATION_RE = r"^\[?(E|G)\d+\]?$"

CONTEXT_CHAR_BUDGET = "char_budget"
CONTEXT_TOKEN_BUDGET_V1 = "token_budget_v1"
CONTEXT_SELECTION_MODES = frozenset({CONTEXT_CHAR_BUDGET, CONTEXT_TOKEN_BUDGET_V1})
DEFAULT_SAFETY_MARGIN_TOKENS = 64

CONSTRAINED_NONE = "none"
CONSTRAINED_JSON_OBJECT = "json_object"
CONSTRAINED_JSON_SCHEMA = "json_schema"
CONSTRAINED_DECODING_MODES = frozenset(
    {CONSTRAINED_NONE, CONSTRAINED_JSON_OBJECT, CONSTRAINED_JSON_SCHEMA}
)
COMPACT_PROMPT_VERSIONS = frozenset({"assist_grounded_v3", "assist_grounded_v4"})


class GenerationConfigError(ValueError):
    """Generation YAML is invalid or contains gold/scenario leakage."""


@dataclass(frozen=True)
class DecodingConfig:
    temperature: float
    top_p: float
    top_k: int
    seed: int
    max_tokens: int
    timeout_s: int
    force_json_object: bool
    constrained_decoding: str = CONSTRAINED_JSON_OBJECT


@dataclass(frozen=True)
class GenerationConfig:
    prompt_version: str
    selection_set_id: str
    packing_set_id: str
    assessment_budget_chars: int
    model_id: str
    chat_model_id: str
    quantization: str
    gguf_filename: str
    generation_context_tokens: int
    scaffold_placeholder_tokens: int
    reserved_output_tokens: int
    schema_id: str
    decoding: DecodingConfig
    notes: str
    path: Path
    context_selection_mode: str = CONTEXT_CHAR_BUDGET
    safety_margin_tokens: int = 0
    evidence_serialization: str = SERIALIZATION_V3_FULL
    generation_policy_mode: str = "full"


def load_generation_config(path: Path | None = None) -> GenerationConfig:
    cfg_path = path or DEFAULT_GENERATION_CONFIG_PATH
    blob = cfg_path.read_text(encoding="utf-8")
    data = yaml.safe_load(blob)
    if not isinstance(data, dict):
        raise GenerationConfigError("generation config must be a mapping")
    values = " ".join(str(v) for k, v in data.items() if k != "notes")
    if "req-" in values.lower() or "scenario_id" in values.lower():
        raise GenerationConfigError("generation config must not contain scenario identifiers")
    raw = data.get("decoding") or {}
    if not isinstance(raw, dict):
        raise GenerationConfigError("decoding must be a mapping")
    prompt_version = str(data.get("prompt_version") or "").strip()
    if not prompt_version:
        raise GenerationConfigError("prompt_version required")
    budget = int(data.get("assessment_budget_chars") or 0)
    if budget != 6000:
        raise GenerationConfigError("assessment_budget_chars must remain 6000")
    schema_id = str(data.get("schema_id") or "").strip()
    if not schema_id:
        schema_id = (
            SCHEMA_COMPACT_ISSUES_V3
            if prompt_version in COMPACT_PROMPT_VERSIONS
            else SCHEMA_OBSERVATIONS_V1
        )
    reserved = int(data.get("reserved_output_tokens") or 768)
    max_tokens = int(raw.get("max_tokens") or reserved)
    if reserved != max_tokens:
        raise GenerationConfigError("reserved_output_tokens must equal decoding.max_tokens")
    mode = str(data.get("context_selection_mode") or CONTEXT_CHAR_BUDGET).strip()
    if mode not in CONTEXT_SELECTION_MODES:
        raise GenerationConfigError("context_selection_mode must be char_budget or token_budget_v1")
    if data.get("safety_margin_tokens") is None:
        margin = DEFAULT_SAFETY_MARGIN_TOKENS if mode == CONTEXT_TOKEN_BUDGET_V1 else 0
    else:
        margin = int(data.get("safety_margin_tokens"))
    if margin < 0:
        raise GenerationConfigError("safety_margin_tokens must be >= 0")
    serialization = str(data.get("evidence_serialization") or SERIALIZATION_V3_FULL).strip()
    if prompt_version in COMPACT_PROMPT_VERSIONS and serialization not in SERIALIZATIONS:
        raise GenerationConfigError("evidence_serialization must be v3_full or v3_compact")
    if prompt_version not in COMPACT_PROMPT_VERSIONS:
        serialization = SERIALIZATION_V3_FULL
    force_json = bool(raw.get("force_json_object", True))
    constrained = str(raw.get("constrained_decoding") or data.get("constrained_decoding") or "").strip()
    if not constrained:
        constrained = CONSTRAINED_JSON_OBJECT if force_json else CONSTRAINED_NONE
    if constrained not in CONSTRAINED_DECODING_MODES:
        raise GenerationConfigError(
            "constrained_decoding must be none, json_object, or json_schema"
        )
    if constrained == CONSTRAINED_JSON_SCHEMA and prompt_version not in COMPACT_PROMPT_VERSIONS:
        raise GenerationConfigError("json_schema constrained decoding requires compact_issues_v3")
    policy_mode = str(data.get("generation_policy_mode") or "full").strip()
    if policy_mode not in POLICY_MODES:
        raise GenerationConfigError("generation_policy_mode must be full or art3_item_iv")
    return GenerationConfig(
        prompt_version=prompt_version,
        selection_set_id=str(data.get("selection_set_id") or "selection_v1"),
        packing_set_id=str(data.get("packing_set_id") or "packing_v1"),
        assessment_budget_chars=budget,
        model_id=str(data.get("model_id") or "qwen2.5_7b_q4"),
        chat_model_id=str(data.get("chat_model_id") or "Qwen/Qwen2.5-7B-Instruct"),
        quantization=str(data.get("quantization") or "Q4_K_M"),
        gguf_filename=str(data.get("gguf_filename") or ""),
        generation_context_tokens=int(data.get("generation_context_tokens") or 4096),
        scaffold_placeholder_tokens=int(data.get("scaffold_placeholder_tokens") or 400),
        reserved_output_tokens=reserved,
        schema_id=schema_id,
        decoding=DecodingConfig(
            temperature=float(raw.get("temperature") if raw.get("temperature") is not None else 0.0),
            top_p=float(raw.get("top_p") if raw.get("top_p") is not None else 1.0),
            top_k=int(raw.get("top_k") if raw.get("top_k") is not None else 40),
            seed=int(raw.get("seed") if raw.get("seed") is not None else 1),
            max_tokens=max_tokens,
            timeout_s=int(raw.get("timeout_s") or 180),
            force_json_object=force_json,
            constrained_decoding=constrained,
        ),
        notes=str(data.get("notes") or "").strip(),
        path=cfg_path,
        context_selection_mode=mode,
        safety_margin_tokens=margin,
        evidence_serialization=serialization,
        generation_policy_mode=policy_mode,
    )

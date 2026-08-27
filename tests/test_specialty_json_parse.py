"""Testes do parser JSON do benchmark de especialidade."""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.run_slm_benchmark_specialty import (  # noqa: E402
    _parse_specialty_json_output,
    _parse_specialty_output,
)
from teleconsultations.slm_benchmark_specialty_prompt import (  # noqa: E402
    PROMPT_VERSION_CHAT_JSON_V3,
    coerce_specialty_field,
    extract_json_object,
    is_json_abstention_value,
)

KNOWN = {"Cardiologia", "Dermatologia"}


def test_extract_json_with_markdown_fence():
    ok, obj = extract_json_object('```json\n{"specialty": "Cardiologia"}\n```')
    assert ok
    assert obj == {"specialty": "Cardiologia"}


def test_abstention_only_empty_string():
    assert is_json_abstention_value("")
    assert coerce_specialty_field("") == ""
    assert not is_json_abstention_value("Sem sugestao")
    assert not is_json_abstention_value([])
    assert not is_json_abstention_value(None)


def test_parse_valid_specialty():
    parsed = _parse_specialty_json_output(
        '{"specialty": "Cardiologia"}',
        known_labels=KNOWN,
    )
    assert parsed["valid_json"] == 1
    assert parsed["has_required_field"] == 1
    assert parsed["parse_success"] == 1
    assert parsed["valid_specialty"] == 1
    assert parsed["is_abstention"] == 0
    assert parsed["is_hallucination"] == 0
    assert parsed["predicted_specialty"] == "Cardiologia"


def test_parse_empty_string_abstention_not_hallucination():
    parsed = _parse_specialty_json_output(
        '{"specialty": ""}',
        known_labels=KNOWN,
    )
    assert parsed["valid_json"] == 1
    assert parsed["is_abstention"] == 1
    assert parsed["is_hallucination"] == 0
    assert parsed["valid_specialty"] == 0
    assert parsed["predicted_specialty"] == ""


def test_parse_sem_sugestao_string_is_not_protocol_abstention():
    parsed = _parse_specialty_json_output(
        '{"specialty": "Sem sugestao"}',
        known_labels=KNOWN,
    )
    assert parsed["is_abstention"] == 1
    assert parsed["is_hallucination"] == 0


def test_parse_empty_list_counts_as_hallucination():
    parsed = _parse_specialty_json_output(
        '{"specialty": []}',
        known_labels=KNOWN,
    )
    assert parsed["valid_json"] == 1
    assert parsed["is_abstention"] == 0
    assert parsed["is_hallucination"] == 1


def test_parse_invalid_json():
    parsed = _parse_specialty_json_output("nao e json", known_labels=KNOWN)
    assert parsed["valid_json"] == 0
    assert parsed["parse_success"] == 0


def test_router_json_v3():
    parsed = _parse_specialty_output(
        '{"specialty": "Dermatologia"}',
        known_labels=KNOWN,
        prompt_version=PROMPT_VERSION_CHAT_JSON_V3,
    )
    assert parsed["valid_json"] == 1
    assert parsed["predicted_specialty"] == "Dermatologia"

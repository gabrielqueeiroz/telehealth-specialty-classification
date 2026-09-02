"""JSON Schema used for llama.cpp constrained decoding (compact issues).

Mechanism: OpenAI-compatible Chat Completions ``response_format`` with
``type=json_schema`` and ``strict=true``. llama.cpp converts the schema to a
GBNF grammar and constrains decoding. This is not ``json_object`` (which only
forces a JSON object, not the compact contract).

Not a gold lookup. Field enums match rag.generation.schemas compact_issues_v3.
Post-generation strict validation remains required.
"""

from __future__ import annotations

COMPACT_ISSUES_SCHEMA_NAME = "compact_issues_v3"

ISSUE_FIELD_ENUM = [
    "doubts",
    "casedescription",
    "clinicalexam",
    "diagnostichypothesis",
    "medicalprescription",
    "focus_or_scope",
    "request_format",
    "telerregulation",
    "information_model",
]

COMPACT_ISSUES_JSON_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "assessment": {
            "type": "string",
            "enum": ["sufficient", "needs_review", "insufficient_evidence"],
        },
        "issues": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {
                        "type": "string",
                        "enum": ["missing", "unclear", "structural"],
                    },
                    "field": {
                        "anyOf": [
                            {"type": "string", "enum": ISSUE_FIELD_ENUM},
                            {"type": "null"},
                        ]
                    },
                    "message": {"type": "string", "minLength": 1},
                    "evidence_ids": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                        "minItems": 1,
                    },
                },
                "required": ["type", "field", "message", "evidence_ids"],
                "additionalProperties": False,
            },
        },
        "limitations": {
            "type": "array",
            "items": {"type": "string", "minLength": 1},
        },
    },
    "required": ["assessment", "issues", "limitations"],
    "additionalProperties": False,
}


def openai_json_schema_response_format() -> dict:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": COMPACT_ISSUES_SCHEMA_NAME,
            "strict": True,
            "schema": COMPACT_ISSUES_JSON_SCHEMA,
        },
    }

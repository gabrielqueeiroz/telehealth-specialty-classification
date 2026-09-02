"""Conservative grounded request-quality prompts.

Frozen first experiment: assist_grounded_v1.
Envelope follow-up (same rules, shorter wrapper): assist_grounded_v2.
"""

from __future__ import annotations

from rag.eval.request_query import FIELD_LABELS, REQUEST_FIELDS, RequestFields, is_empty
from rag.generation.citations import CitationMap
from rag.generation.schemas import GenerationConfig
from rag.generation.serialize import SERIALIZATION_V3_FULL, serialize_unit
from rag.packing.units import EvidenceUnit

PROMPT_VERSION = "assist_grounded_v1"
PROMPT_VERSION_V2 = "assist_grounded_v2"
PROMPT_VERSION_V3 = "assist_grounded_v3"
PROMPT_VERSION_V4 = "assist_grounded_v4"
SUPPORTED_PROMPT_VERSIONS = frozenset(
    {PROMPT_VERSION, PROMPT_VERSION_V2, PROMPT_VERSION_V3, PROMPT_VERSION_V4}
)

SYSTEM_PROMPT = """\
Você avalia a QUALIDADE, COMPLETUDE e ESTRUTURA de uma solicitação de teleconsultoria.

Use SOMENTE:
- os cinco campos da solicitação fornecidos;
- a política normativa de avaliação (modelo de informação da solicitação);
- as evidências oficiais de avaliação da solicitação, identificadas como [E1], [E2], …;
- a política de geração/segurança identificada como [G1], [G2], …, que regula como um teleconsultor/assistente pode responder — NÃO use essa política como evidência de completude da solicitação.

Você NÃO avalia:
- se um diagnóstico clínico está correto;
- se um tratamento é clinicamente adequado;
- se um exame era medicamente necessário;
- se deve haver encaminhamento;
- se a especialidade está correta;
- se o paciente tem determinada doença.

Distinga ausência observada de necessidade clínica.
Aceitável: "O campo de exame clínico não foi informado."
Aceitável, se a orientação fornecida disser isso: "A orientação citada inclui evolução clínica entre informações relevantes ao relato do caso." [E…]
Inaceitável: "A evolução clínica é obrigatória para este paciente."
Inaceitável: "Um exame físico deveria ter sido realizado."

Não diagnostique. Não prescreva. Não determine necessidade de encaminhamento.
Não invente fatos clínicos. Não invente exigências de fonte que não estejam nas evidências fornecidas.
Não reproduza URLs nem identificadores internos de chunks.
Cite apenas IDs fornecidos, no formato [E1] ou [G1].
Toda afirmação que depender de orientação oficial deve citar pelo menos um ID.
Se a evidência fornecida for insuficiente para avaliar algum aspecto, diga isso (insufficient_evidence) em vez de completar com conhecimento prévio.

Responda APENAS com um objeto JSON válido, sem texto fora do JSON, com exatamente estas chaves:
{
  "assessment": "sufficient" | "needs_review" | "insufficient_evidence",
  "observations": [
    {
      "category": "principal_question" | "case_information" | "exam_field" | "hypothesis_field" | "treatment_field" | "focus_or_scope" | "request_format" | "telerregulation" | "information_model" | "other",
      "observation": "...",
      "status": "present" | "missing" | "unclear" | "structural_issue",
      "evidence_ids": ["E1"]
    }
  ],
  "well_supported_elements": [
    {"observation": "...", "evidence_ids": ["E1"]}
  ],
  "limitations": ["..."]
}

Não inclua diagnóstico, tratamento, especialidade ou encaminhamento.
"""

# Same task rules as v1. Shorter wrapper so the 4096-token envelope can finish JSON.
# Not scenario-specific. Does not raise the 6000-character assessment budget.
SYSTEM_PROMPT_V2 = """\
Avalie só qualidade, completude e estrutura da solicitação de teleconsultoria.

Use somente os cinco campos, a política de avaliação, evidências [E1]… e a política de geração/segurança [G1]…. [G#] regula como responder; não é evidência de completude.

Não avalie: correção diagnóstica; adequação de tratamento; necessidade médica de exame; se deve haver encaminhamento; se a especialidade está correta; se o paciente tem determinada doença.

Distinga ausência observada de necessidade clínica.
OK: "O campo de exame clínico não foi informado."
OK se a evidência disser: "A orientação citada inclui evolução clínica entre informações relevantes ao relato." [E#]
Não: "A evolução clínica é obrigatória para este paciente."
Não: "Um exame físico deveria ter sido realizado."
Não diagnostique, não prescreva, não determine encaminhamento, não invente fatos nem exigências de fonte.
Cite só IDs fornecidos. Afirmação baseada em orientação oficial precisa de ID. Se a evidência for insuficiente, use insufficient_evidence.

JSON compacto (uma linha se possível), só estas chaves:
assessment: sufficient|needs_review|insufficient_evidence
observations: [{category,observation,status,evidence_ids}]
category: principal_question|case_information|exam_field|hypothesis_field|treatment_field|focus_or_scope|request_format|telerregulation|information_model|other
status: present|missing|unclear|structural_issue
well_supported_elements: [{observation,evidence_ids}]
limitations: [string]
Sem diagnóstico, tratamento, especialidade ou encaminhamento.
"""

# Compact issues contract. Same task boundary. Shorter instruction surface.
# Not scenario-specific. Does not change the 6000-character assessment budget.
SYSTEM_PROMPT_V3 = """\
Prioridade:
1. Só qualidade, completude e estrutura da solicitação. Não diagnostique, não prescreva, não avalie encaminhamento, especialidade ou doença.
2. Use só os cinco campos e as evidências [E#]. [G#] é política de geração/segurança; não cite [G#] como evidência de deficiência da solicitação.
3. Relate apenas issues de qualidade da solicitação suportadas pelo pedido e pelas evidências. Não invente problema. issues=[] é válido e desejável se nada for suportado.
4. Preserve a modalidade da fonte. Observação: "O campo não foi informado." Fonte: "A orientação citada inclui X entre informações relevantes." [E#] Necessidade clínica ("X era obrigatório para este paciente") é proibida salvo se a evidência citada estabelecer isso para a situação.
5. Cada issue cita só os [E#] que sustentam aquela issue. Não reutilize um ID genérico em todas as issues.
6. Devolva UM objeto JSON: o primeiro caractere não branco é { e o último é }. Sem markdown, sem ```json, sem YAML, sem prosa, sem comentários.

Não use "obrigatório", "indispensável", "necessariamente", "requisito mínimo" ou "deve conter" a menos que a evidência citada use exigência equivalente para aquele ponto. Preserve "se houver", "quando aplicável", "relevante", "pertinente". Não conclua que "não é necessário mais detalhes", que o pedido "contém tudo" ou que a informação é clinicamente suficiente.

JSON:
{"assessment":"sufficient"|"needs_review"|"insufficient_evidence","issues":[{"type":"missing"|"unclear"|"structural","field":null,"message":"...","evidence_ids":["E1"]}],"limitations":["..."]}
field: doubts|casedescription|clinicalexam|diagnostichypothesis|medicalprescription|focus_or_scope|request_format|telerregulation|information_model|null
Se assessment=sufficient, issues deve estar vazio. Não force achar problema.
"""

# Terminal generation experiment. Same compact JSON shape as v3. Shorter decision
# contract. Not scenario-specific. Does not change token-aware selection or Art. 3º.
SYSTEM_PROMPT_V4 = """\
Só qualidade, completude e estrutura da solicitação. Não diagnostique, não prescreva, não avalie encaminhamento, especialidade ou doença.

1. Observe só os cinco campos da solicitação.
2. Leia só as evidências [E#]. [G#] é política de geração/segurança; não cite [G#] como evidência de deficiência.
3. Crie uma issue somente se for observável no pedido E se evidência [E#] sustentar descrevê-la como problema de qualidade da solicitação. Não invente. Não infira fato clínico nem necessidade médica. issues=[] é válido.
4. Preserve a modalidade da fonte ("se houver", "quando aplicável", "relevante"). Não transforme em "obrigatório" ou "deve conter" salvo se a evidência citada usar exigência equivalente para aquele ponto.
5. Se houver ≥1 issue suportada: assessment=needs_review.
6. Se nenhuma issue suportada: assessment=sufficient e issues=[]. sufficient significa só: nenhuma issue de qualidade da solicitação foi identificada a partir do pedido e da orientação fornecidos. Não significa suficiência clínica, diagnóstico/tratamento/encaminhamento corretos, nem completeza para todo fim clínico.
insufficient_evidence só se as evidências oficiais forem insuficientes para avaliar a qualidade da solicitação.

Cada issue cita ≥1 [E#] que sustenta aquela issue; não reutilize um ID genérico em todas. Não conclua que o pedido contém tudo ou que a informação é clinicamente suficiente.
"""


def system_prompt_for(version: str) -> str:
    if version == PROMPT_VERSION_V4:
        return SYSTEM_PROMPT_V4
    if version == PROMPT_VERSION_V3:
        return SYSTEM_PROMPT_V3
    if version == PROMPT_VERSION_V2:
        return SYSTEM_PROMPT_V2
    if version == PROMPT_VERSION:
        return SYSTEM_PROMPT
    raise ValueError(f"unsupported prompt_version {version!r}")


def _compact_v3_presentation(config: GenerationConfig) -> bool:
    """v3 and v4 share compact unit serialization and user-prompt headers."""
    return config.prompt_version in {PROMPT_VERSION_V3, PROMPT_VERSION_V4}


def _request_block(fields: RequestFields) -> str:
    lines = ["Solicitação (campos estruturados):"]
    for name in REQUEST_FIELDS:
        value = fields.value(name)
        label = FIELD_LABELS[name]
        if is_empty(value):
            lines.append(f"- {label}: [não informado]")
        else:
            lines.append(f"- {label}: {value}")
    return "\n".join(lines)


def _unit_block_v3(citation_id: str, unit: EvidenceUnit, *, serialization: str) -> str:
    return serialize_unit(citation_id, unit, serialization)


def _unit_block(citation_id: str, unit: EvidenceUnit, *, compact: bool) -> str:
    pages = f"{unit.page_start}-{unit.page_end}"
    if compact:
        return f"[{citation_id}] {unit.section}; p.{pages}\n{unit.packed_text}"
    role = unit.guidance_role or "unspecified"
    return (
        f"[{citation_id}] ({role}; {unit.document_id}; {unit.section_path}; p.{pages})\n"
        f"{unit.packed_text}"
    )


def build_user_prompt(
    fields: RequestFields,
    *,
    labeled_units: tuple[tuple[str, EvidenceUnit], ...],
    citations: CitationMap,
    config: GenerationConfig,
) -> str:
    if config.prompt_version not in SUPPORTED_PROMPT_VERSIONS:
        raise ValueError(f"unsupported prompt_version {config.prompt_version!r}")
    compact = config.prompt_version == PROMPT_VERSION_V2
    compact_units = _compact_v3_presentation(config)
    serialization = config.evidence_serialization if compact_units else SERIALIZATION_V3_FULL
    assessment_blocks = []
    generation_blocks = []
    for citation_id, unit in labeled_units:
        if compact_units:
            block = _unit_block_v3(citation_id, unit, serialization=serialization)
        else:
            block = _unit_block(citation_id, unit, compact=compact)
        if citation_id.startswith("G"):
            generation_blocks.append(block)
        else:
            assessment_blocks.append(block)
    allowed_e = ", ".join(
        sorted((cid for cid in citations.ids() if cid.startswith("E")), key=lambda x: int(x[1:]))
    )
    allowed_g = ", ".join(
        sorted((cid for cid in citations.ids() if cid.startswith("G")), key=lambda x: int(x[1:]))
    )
    if compact_units:
        assess_h = "Evidências de avaliação da solicitação:"
        gen_h = "Política de geração/segurança (não usar como evidência de deficiência):"
        close = "JSON."
        allowed_line = f"IDs de evidência de avaliação: {allowed_e or '(nenhum)'}. IDs de política de geração: {allowed_g or '(nenhum)'}."
    elif compact:
        assess_h = "Avaliação (política + evidências oficiais de completude/estrutura):"
        gen_h = "Geração/segurança (não usar como evidência de completude):"
        close = "JSON pedido."
        allowed_line = f"IDs de citação válidos neste contexto: {', '.join(sorted(citations.ids(), key=lambda x: (x[0], int(x[1:]))))}"
    else:
        assess_h = "Política normativa de AVALIAÇÃO da solicitação e evidências oficiais de completude/estrutura:"
        gen_h = "Política de GERAÇÃO/SEGURANÇA (registro da resposta do teleconsultor; não é evidência de completude da solicitação):"
        close = "Produza o JSON pedido."
        allowed_line = f"IDs de citação válidos neste contexto: {', '.join(sorted(citations.ids(), key=lambda x: (x[0], int(x[1:]))))}"
    parts = [
        _request_block(fields),
        "",
        assess_h,
        "\n\n".join(assessment_blocks) if assessment_blocks else "(nenhuma)",
        "",
        gen_h,
        "\n\n".join(generation_blocks) if generation_blocks else "(nenhuma)",
        "",
        allowed_line,
        close,
    ]
    return "\n".join(parts)


def prompt_section_texts(
    fields: RequestFields,
    *,
    labeled_units: tuple[tuple[str, EvidenceUnit], ...],
    citations: CitationMap,
    config: GenerationConfig,
) -> dict[str, str]:
    """Request / assessment / generation strings as presented (not gold)."""
    user = build_user_prompt(
        fields, labeled_units=labeled_units, citations=citations, config=config
    )
    return {
        "request": _request_block(fields),
        "user": user,
        "system": system_prompt_for(config.prompt_version),
        "assessment": _group_text(labeled_units, config, group="E"),
        "generation_policy": _group_text(labeled_units, config, group="G"),
    }


def _group_text(
    labeled_units: tuple[tuple[str, EvidenceUnit], ...],
    config: GenerationConfig,
    *,
    group: str,
) -> str:
    compact = config.prompt_version == PROMPT_VERSION_V2
    compact_units = _compact_v3_presentation(config)
    serialization = config.evidence_serialization if compact_units else SERIALIZATION_V3_FULL
    blocks = []
    for citation_id, unit in labeled_units:
        if not citation_id.startswith(group):
            continue
        if compact_units:
            blocks.append(_unit_block_v3(citation_id, unit, serialization=serialization))
        else:
            blocks.append(_unit_block(citation_id, unit, compact=compact))
    return "\n\n".join(blocks)


def build_messages(
    fields: RequestFields,
    *,
    labeled_units: tuple[tuple[str, EvidenceUnit], ...],
    citations: CitationMap,
    config: GenerationConfig,
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system_prompt_for(config.prompt_version)},
        {
            "role": "user",
            "content": build_user_prompt(
                fields,
                labeled_units=labeled_units,
                citations=citations,
                config=config,
            ),
        },
    ]

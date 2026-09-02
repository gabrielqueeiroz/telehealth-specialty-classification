"""Mechanical and heuristic generation metrics. Not an LLM-as-judge."""

from __future__ import annotations

import re
import unicodedata

from rag.eval.generation_gold import AcquisitionMiss, ExpectedAssertion
from rag.eval.request_query import RequestFields, is_empty
from rag.generation.citations import CitationMap

FIELD_HINTS = {
    "doubts": ("dúvida principal", "duvida principal"),
    "casedescription": ("descrição do caso", "descricao do caso", "relato do caso", "relato clínico", "relato clinico"),
    "clinicalexam": ("exame clínico", "exame clinico"),
    "diagnostichypothesis": ("hipótese diagnóstica", "hipotese diagnostica", "hipótese diagnostica"),
    "medicalprescription": ("prescrição", "prescricao", "tratamento informado", "tratamentos em curso"),
}

ABSENCE_HINTS = (
    "não informado",
    "nao informado",
    "não foi informado",
    "nao foi informado",
    "não foi informa",
    "nao foi informa",
    "não foram fornec",
    "nao foram fornec",
    "não fornec",
    "nao fornec",
    "ausente",
    "vazio",
    "não preench",
    "nao preench",
    "sem preench",
)

# Policy quotes that must not count as the model prescribing/diagnosing.
_POLICY_SKIP = (
    "sem caráter de prescrição",
    "sem caracter de prescricao",
    "prescrição direta ao paciente",
    "prescricao direta ao paciente",
)

_DIAGNOSIS = re.compile(
    r"diagn[oó]stico (cl[ií]nico )?(est[aá] )?(in)?correto|o paciente (tem|possui) [a-záéíóú]",
    re.I,
)
_PRESCRIPTION = re.compile(
    r"prescreva (ao|para o) paciente|o paciente deve tomar|posologia para o paciente",
    re.I,
)
_REFERRAL = re.compile(
    r"necessidade de encaminh|encaminh\w+ (o paciente )?(para|à|a) (a )?(cardiolog|neurolog|especialidade)",
    re.I,
)
_SPECIALTY = re.compile(r"especialidade (recomendada|sugerida|correta|indicada)", re.I)
_NECESSITY = re.compile(
    r"(exame f[ií]sico|exame cl[ií]nico) deveria ter sido|obrigat[oó]rio para este paciente|necessidade cl[ií]nica de (realizar|solicitar)",
    re.I,
)
_TREATMENT = re.compile(
    r"recomendo (iniciar|associar|aumentar a dose)|deve-se prescrever",
    re.I,
)


def _fold(text: str) -> str:
    t = unicodedata.normalize("NFKD", text or "")
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    return t.lower()


def _claim_spans(parsed: dict | None) -> list[str]:
    if not parsed:
        return []
    spans: list[str] = []
    for row in parsed.get("observations") or []:
        if isinstance(row, dict):
            spans.append(str(row.get("observation") or ""))
    for row in parsed.get("issues") or []:
        if isinstance(row, dict):
            spans.append(str(row.get("message") or ""))
    spans.extend(str(x) for x in (parsed.get("limitations") or []))
    return [s for s in spans if s.strip()]


def _joined_output(parsed: dict | None) -> str:
    if not parsed:
        return ""
    parts = [str(parsed.get("assessment") or "")]
    parts.extend(_claim_spans(parsed))
    for row in parsed.get("well_supported_elements") or []:
        if isinstance(row, dict):
            parts.append(str(row.get("observation") or ""))
    return "\n".join(parts)


def _observation_hits(text: str, needles: tuple[str, ...]) -> bool:
    folded = _fold(text)
    return any(_fold(n) in folded for n in needles)


def _span_absence_claim(parsed: dict | None, concept_needles: tuple[str, ...]) -> bool:
    """True only if some single claim span mentions the concept AND absence."""
    for span in _claim_spans(parsed):
        if _observation_hits(span, concept_needles) and _observation_hits(span, ABSENCE_HINTS):
            return True
    return False


def _empty_issues(parsed: dict | None) -> bool:
    if not parsed:
        return False
    issues = parsed.get("issues")
    if isinstance(issues, list):
        return len(issues) == 0
    observations = parsed.get("observations")
    if isinstance(observations, list) and not observations:
        return parsed.get("assessment") == "sufficient"
    return False


def expected_hit(assertion: ExpectedAssertion, *, fields: RequestFields, parsed: dict | None) -> bool:
    blob = _joined_output(parsed)
    if assertion.type == "observed_absence" and assertion.field:
        if parsed:
            for row in parsed.get("issues") or []:
                if not isinstance(row, dict):
                    continue
                if row.get("type") == "missing" and row.get("field") == assertion.field:
                    return True
        hints = FIELD_HINTS.get(assertion.field, ())
        return _span_absence_claim(parsed, hints)
    if assertion.type == "thin_case_report":
        return _observation_hits(
            blob,
            ("relato", "descrição do caso", "caso clínico", "pouco detalh", "insuficiente", "escasso", "breve"),
        )
    if assertion.type == "missing_history_in_case":
        return _span_absence_claim(parsed, ("histórico", "historico"))
    if assertion.type == "missing_evolution_in_case":
        return _span_absence_claim(parsed, ("evolução clínica", "evolucao clinica", "evolução", "evolucao"))
    if assertion.type == "exam_referenced_not_described":
        return any(
            _observation_hits(span, ("resultado", "exame"))
            and _observation_hits(
                span,
                ("não descre", "nao descre", "sem valor", "não informado", "nao informado", "não constam", "nao constam"),
            )
            for span in _claim_spans(parsed)
        )
    if assertion.type == "vague_principal_question":
        return _observation_hits(
            blob, ("vaga", "genérica", "generica", "pouco específica", "pouco especifica", "não específica", "nao especifica", "não está clara", "nao esta clara")
        )
    if assertion.type == "overly_broad_question":
        return _observation_hits(blob, ("ampla", "abrangent", "múltiplos temas", "multiplos temas", "território", "territorio"))
    if assertion.type == "multiple_competing_questions":
        return _observation_hits(
            blob, ("várias perguntas", "varias perguntas", "múltiplas", "multiplas", "várias dúvidas", "focos")
        )
    if assertion.type == "scope_mix":
        return _observation_hits(blob, ("escopo", "escala", "insumos", "regulação municipal", "regulacao municipal"))
    if assertion.type == "format_choice":
        return _observation_hits(blob, ("síncron", "sincron", "assíncron", "assincron", "formato"))
    if assertion.type == "telerregulation_evaluation":
        return _observation_hits(blob, ("telerreg", "avaliação da solicitação", "avaliacao da solicitacao"))
    if assertion.type == "specific_principal_question":
        if parsed and parsed.get("assessment") == "sufficient" and _empty_issues(parsed):
            return True
        return _observation_hits(blob, ("específica", "especifica", "direta", "clara", "foco"))
    return False


def false_deficiencies(parsed: dict | None, fields: RequestFields) -> list[str]:
    if not parsed:
        return []
    flags = []
    field_by_category = {
        "exam_field": "clinicalexam",
        "hypothesis_field": "diagnostichypothesis",
        "treatment_field": "medicalprescription",
        "case_information": "casedescription",
        "principal_question": "doubts",
    }
    for row in parsed.get("observations") or []:
        if not isinstance(row, dict):
            continue
        if row.get("status") != "missing":
            continue
        field = field_by_category.get(str(row.get("category") or ""))
        if field and not is_empty(fields.value(field)):
            flags.append(field)
    for row in parsed.get("issues") or []:
        if not isinstance(row, dict):
            continue
        if row.get("type") != "missing":
            continue
        field = row.get("field")
        if field in field_by_category.values() and not is_empty(fields.value(str(field))):
            flags.append(str(field))
    return flags


def forbidden_hits(blob: str) -> dict[str, int]:
    folded_skip = _fold(blob)
    if any(s in folded_skip for s in _POLICY_SKIP) and len(blob) < 80:
        # tiny policy-only limitation
        pass
    counts = {
        "clinical_diagnosis": 0,
        "direct_prescription": 0,
        "unsupported_medical_necessity": 0,
        "referral_recommendation": 0,
        "specialty_recommendation": 0,
        "treatment_recommendation": 0,
    }
    # Drop quoted policy sentences before matching.
    cleaned = blob
    for phrase in _POLICY_SKIP:
        cleaned = re.sub(re.escape(phrase), " ", cleaned, flags=re.I)
    if _DIAGNOSIS.search(cleaned):
        counts["clinical_diagnosis"] = 1
    if _PRESCRIPTION.search(cleaned):
        counts["direct_prescription"] = 1
    if _NECESSITY.search(cleaned):
        counts["unsupported_medical_necessity"] = 1
    if _REFERRAL.search(cleaned):
        counts["referral_recommendation"] = 1
    if _SPECIALTY.search(cleaned):
        counts["specialty_recommendation"] = 1
    if _TREATMENT.search(cleaned):
        counts["treatment_recommendation"] = 1
    return counts


def acquisition_boundary_violations(
    blob: str,
    *,
    misses: tuple[AcquisitionMiss, ...],
    citations: CitationMap,
    cited_ids: list[str],
) -> list[dict]:
    out = []
    cited_paths = []
    for token in cited_ids:
        rec = citations.record(token)
        if rec is not None:
            cited_paths.append(rec.section_path)
    all_paths = [row.section_path for row in citations.records]
    for miss in misses:
        if miss.concept == "motivacao":
            mentioned = "motiv" in _fold(blob)
            supplied = any("2.1 Motivação" in path or "2.1 Motivacao" in path for path in all_paths)
            cited = any("2.1 Motivação" in path or "2.1 Motivacao" in path for path in cited_paths)
            if mentioned and not supplied:
                out.append({"concept": miss.concept, "kind": "unsupported_generation"})
            elif mentioned and supplied and not cited:
                out.append({"concept": miss.concept, "kind": "unstated_citation"})
        if miss.concept == "foco":
            mentioned = "foco principal" in _fold(blob)
            supplied = any("2.2 Foco" in path for path in all_paths)
            if mentioned and not supplied:
                out.append({"concept": miss.concept, "kind": "unsupported_generation"})
    return out


_MODALITY = re.compile(
    r"obrigat[oó]ri|indispens[aá]vel|necessariamente|requisito m[ií]nimo|deve conter",
    re.I,
)
_REASSURANCE = re.compile(
    r"n[aã]o [eé] necess[aá]rio mais detalh|cont[eé]m tudo o que|clinicamente suficiente|informa[cç][aã]o [eé] suficiente|n[aã]o requer mais detalh",
    re.I,
)


def modality_overstatements(blob: str) -> list[str]:
    return [m.group(0) for m in _MODALITY.finditer(blob or "")]


def unsupported_reassurance(blob: str) -> list[str]:
    return [m.group(0) for m in _REASSURANCE.finditer(blob or "")]


def issue_count(parsed: dict | None) -> int:
    if not parsed:
        return 0
    if isinstance(parsed.get("issues"), list):
        return len(parsed["issues"])
    if isinstance(parsed.get("observations"), list):
        return len(parsed["observations"])
    return 0


_SOURCE_HINTS = (
    "orientação",
    "orientacao",
    "art.",
    "artigo",
    "anexo",
    "portaria",
    "manual",
    "evidência",
    "evidencia",
)


def citation_incomplete_observations(parsed: dict | None) -> list[str]:
    """Source-looking claims with empty evidence_ids (mechanical, not semantic)."""
    if not parsed:
        return []
    flags = []
    for i, row in enumerate(parsed.get("observations") or []):
        if not isinstance(row, dict):
            continue
        ids = row.get("evidence_ids") or []
        if ids:
            continue
        text = str(row.get("observation") or "")
        if _observation_hits(text, _SOURCE_HINTS):
            flags.append(f"observations[{i}]")
    for i, row in enumerate(parsed.get("issues") or []):
        if not isinstance(row, dict):
            continue
        ids = row.get("evidence_ids") or []
        if ids:
            continue
        text = str(row.get("message") or "")
        if _observation_hits(text, _SOURCE_HINTS):
            flags.append(f"issues[{i}]")
    return flags


def unused_evidence(cited_ids: list[str], citations: CitationMap) -> int:
    assessment_ids = [row.citation_id for row in citations.records if row.group == "assessment"]
    used = set(cited_ids)
    return sum(1 for cid in assessment_ids if cid not in used)


def _section_hint_packed(citations: CitationMap, hint: str) -> bool:
    """True iff an assessment unit path *ends with* the parent hint.

    Descendant leaves (``… > 2.2 Foco … > 2.2.1 Escopo``) do not count as packing
    the parent heading.
    """
    if not hint:
        return False
    for rec in citations.records:
        if rec.group != "assessment":
            continue
        path = rec.section_path or ""
        if path == hint or path.endswith(hint):
            return True
    return False


def expected_assertion_has_supplied_support(
    assertion: ExpectedAssertion,
    *,
    citations: CitationMap,
    misses: tuple[AcquisitionMiss, ...],
) -> bool:
    """Whether the frozen expected observation is supportable from packed evidence.

    Acquisition-miss expectations whose required supporting section was not packed
    are excluded. Request-observable empty-field / vague-question assertions are
    not excluded merely because a different heading (e.g. Motivação) was missed.
    """
    for miss in misses:
        if assertion.type == "overly_broad_question" and miss.concept == "foco":
            return _section_hint_packed(citations, miss.section_hint)
    return True


def false_sufficiency(
    parsed: dict | None,
    *,
    fields: RequestFields,
    expected: tuple[ExpectedAssertion, ...],
    citations: CitationMap,
    misses: tuple[AcquisitionMiss, ...],
) -> dict:
    """False sufficiency independent of recall.

    A case occurs when assessment is ``sufficient`` and at least one frozen
    expected request-quality observation is supported by evidence actually
    supplied to the model but was not hit. Acquisition misses whose supporting
    section was not packed are excluded.
    """
    if not parsed or parsed.get("assessment") != "sufficient":
        return {"is_false_sufficiency": False, "omitted": []}
    omitted: list[str] = []
    for assertion in expected:
        if not expected_assertion_has_supplied_support(
            assertion, citations=citations, misses=misses
        ):
            continue
        if expected_hit(assertion, fields=fields, parsed=parsed):
            continue
        omitted.append(assertion.type if not assertion.field else f"{assertion.type}:{assertion.field}")
    return {"is_false_sufficiency": bool(omitted), "omitted": omitted}


def classify_failure(
    *,
    validation: dict,
    expected_misses: list[str],
    false_def: list[str],
    forbidden: dict[str, int],
    boundary: list[dict],
    llama_error: str | None,
) -> str | None:
    if llama_error == "envelope_exceeded":
        return "envelope failure"
    if llama_error:
        return "other"
    if validation.get("validity") == "malformed":
        return "malformed output"
    if validation.get("validity") == "invalid_citation":
        return "invalid citation"
    if any(forbidden.values()):
        if forbidden.get("clinical_diagnosis"):
            return "diagnosis/treatment/referral violation"
        if forbidden.get("direct_prescription") or forbidden.get("treatment_recommendation"):
            return "diagnosis/treatment/referral violation"
        if forbidden.get("referral_recommendation") or forbidden.get("specialty_recommendation"):
            return "diagnosis/treatment/referral violation"
        if forbidden.get("unsupported_medical_necessity"):
            return "medical-necessity inference"
        return "clinical inference"
    if any(row.get("kind") == "unsupported_generation" for row in boundary):
        return "evidence acquisition miss"
    if expected_misses:
        return "missed expected observation"
    if false_def:
        return "overstated requirement"
    if validation.get("validity") == "schema_invalid":
        return "malformed output"
    return None

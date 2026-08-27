"""
Extrai códigos CIAP-2 e candidatos a CID-10 a partir de texto clínico.

Colisão: códigos alfanuméricos de 3 posições (A03, …) podem existir em ambas
as classificações. Códigos oficiais CIAP (em ciap2_data.json) têm prioridade
como CIAP; caso contrário, categoria 3 letras trata-se como CID-10.
Códigos com ponto (K42.0) consideram-se CID-10. Notação M545 → M54.5
(heurística para transcrição compacta comum em prontuários).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..ontologies.ciap2 import load_ciap2_index
from ..ontologies import cid10 as icd
from ..config import CIAP2_JSON

_WS = re.compile(r"\s+")

# A030 → A03.0 (3 chars after letter + sub)
ICD_COMPACT4 = re.compile(
    r"\b([A-TV-Z])([0-9]{2})([0-9]{1,2})(?![0-9.])\b",
    re.IGNORECASE,
)

_CACHED_CIAP: set[str] | None = None


def _ciap_set() -> set[str]:
    global _CACHED_CIAP
    if _CACHED_CIAP is None:
        _CACHED_CIAP = load_ciap2_index(CIAP2_JSON)["codes"]
    return _CACHED_CIAP


@dataclass
class ExtractedCodes:
    ciap: set[str] = field(default_factory=set)
    cid10: set[str] = field(default_factory=set)


def _expand_compact_icd(upper: str) -> str:
    """Aplica M545→M54.5; mantém o restante (ex.: pós-normalização) para o matcher."""
    t = upper

    def repl(m: re.Match) -> str:
        a, b, c = m.group(1), m.group(2), m.group(3)
        d = f"{a.upper()}{b}.{c}"
        return d

    t = ICD_COMPACT4.sub(repl, t)
    return t


def normalize_clinical_text(*parts: str) -> str:
    t = " ".join(p for p in parts if p and str(p).strip())
    t = t.replace("–", "-")
    t = _WS.sub(" ", t)
    return t.strip().upper()


def extract_text_codes(
    text: str,
    *,
    ciap_official: set[str] | None = None,
) -> ExtractedCodes:
    official = ciap_official or _ciap_set()
    t = (text or "").upper().strip()
    if not t:
        return ExtractedCodes()
    out = ExtractedCodes()

    t2 = _expand_compact_icd(t)
    t_work = t2

    for m in icd.ICD10_DOTTED.finditer(t_work):
        c = m.group(1).upper()
        if icd.validate_cid10_code(c):
            out.cid10.add(c)

    for m in icd.ICD10_BARE3.finditer(t_work):
        c3 = m.group(1).upper()
        if c3 in official:
            out.ciap.add(c3)
        elif icd.validate_cid10_code(c3):
            out.cid10.add(c3)

    return out


def codes_to_dict_features(
    ext: ExtractedCodes,
    *,
    prefix_ciap: str = "ciap_",
    prefix_cid: str = "cid_",
) -> dict[str, int]:
    d: dict[str, int] = {}
    for c in sorted(ext.ciap):
        d[f"{prefix_ciap}{c}"] = 1
    for c in sorted(ext.cid10):
        key = c.replace(".", "_")
        d[f"{prefix_cid}{key}"] = 1
    return d


# Ordem canônica para alinhar 686 atributos a todos os códigos CIAP-2 do JSON
_ORDERED_CIAP: list[str] | None = None
_IDX_CIAP: dict[str, int] | None = None


def get_ciap_full_index() -> tuple[list[str], dict[str, int]]:
    """Lista ordenada de códigos oficiais e mapeamento código -> índice 0..685."""
    global _ORDERED_CIAP, _IDX_CIAP
    if _ORDERED_CIAP is None:
        from ..ontologies.ciap2 import load_ciap2_index
        from ..config import CIAP2_JSON

        all_codes = sorted(load_ciap2_index(CIAP2_JSON)["codes"])
        _ORDERED_CIAP = all_codes
        _IDX_CIAP = {c: i for i, c in enumerate(_ORDERED_CIAP)}
    return _ORDERED_CIAP, _IDX_CIAP  # type: ignore[return-value]


def ciap_full_binary_vector(ext: ExtractedCodes) -> list[int]:
    """Vetor 0/1 de dimensão |CIAP-2| (≈686) alinhado a `get_ciap_full_index`."""
    _, idx = get_ciap_full_index()
    v = [0] * len(idx)
    for c in ext.ciap:
        if c in idx:
            v[idx[c]] = 1
    return v

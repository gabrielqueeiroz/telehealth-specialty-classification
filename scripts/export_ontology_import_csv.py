"""Gera CSVs de importação no schema de hipoteses_diagnosticas a partir dos CodeSystems FHIR."""

from __future__ import annotations

import csv
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "teleconsultations" / "ontologies" / "import"


def load_concepts(path: Path) -> list[tuple[str, str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows: list[tuple[str, str]] = []
    for c in data.get("concept") or []:
        code = str(c.get("code") or "").strip()
        display = str(c.get("display") or "").strip()
        if code:
            rows.append((code, display))
    return rows


def cid_to_db_format(compact: str) -> str:
    compact = compact.strip().upper().replace(" ", "").replace(".", "")
    if len(compact) <= 3:
        return compact
    return f"{compact[:3]}.{compact[3:]}"


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ciap = load_concepts(REPO / "CodeSystem-BRCIAP2.json")
    cid = load_concepts(REPO / "CodeSystem-BRCID10.json")

    ciap_rows = [
        {
            "tipo": "CIAP2",
            "codigo": code.upper(),
            "descricao": display,
            "codigo_codesystem": code.upper(),
        }
        for code, display in ciap
    ]
    cid_rows = [
        {
            "tipo": "CID10",
            "codigo": cid_to_db_format(code),
            "descricao": display,
            "codigo_codesystem": code.upper().replace(".", ""),
        }
        for code, display in cid
    ]

    write_csv(OUT / "hipoteses_diagnosticas_ciap2.csv", ciap_rows)
    write_csv(OUT / "hipoteses_diagnosticas_cid10.csv", cid_rows)

    manifest = {
        "oracle_ciap2": {
            "file": "CodeSystem-BRCIAP2.json",
            "url": "http://www.saude.gov.br/fhir/r4/CodeSystem/BRCIAP2",
            "version": "1.0.3",
            "n": len(ciap_rows),
        },
        "oracle_cid10": {
            "file": "CodeSystem-BRCID10.json",
            "n": len(cid_rows),
            "codigo_format": "banco usa ponto (M54.5); CodeSystem FHIR usa compacto (M545)",
        },
        "target_table": "hipoteses_diagnosticas",
        "upsert_key": ["tipo", "codigo"],
        "import_files": [
            "teleconsultations/ontologies/import/hipoteses_diagnosticas_ciap2.csv",
            "teleconsultations/ontologies/import/hipoteses_diagnosticas_cid10.csv",
        ],
    }
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[ok] CIAP2={len(ciap_rows)} CID10={len(cid_rows)} -> {OUT}")


if __name__ == "__main__":
    main()

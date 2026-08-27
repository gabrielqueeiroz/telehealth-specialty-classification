from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd

from teleconsultations.config import INTERNAL_CSV, REPO_ROOT
from teleconsultations.preprocessing.codes import extract_text_codes, normalize_clinical_text


TEXT_COLS = [
    "doubts",
    "casedescription",
    "clinicalexam",
    "diagnostichypothesis",
    "medicalprescription",
]


def build_observed_cid10_bundle() -> dict:
    df = pd.read_csv(INTERNAL_CSV, dtype=str).fillna("")
    codes: set[str] = set()
    for _, row in df[TEXT_COLS].iterrows():
        text = normalize_clinical_text(*(row.get(c, "") for c in TEXT_COLS))
        if not text:
            continue
        ext = extract_text_codes(text)
        codes.update(ext.cid10)

    concepts = [{"code": code, "display": ""} for code in sorted(codes)]
    return {
        "resourceType": "CodeSystem",
        "id": "cid10-local-observed",
        "url": "urn:local:cid10:observed",
        "name": "CID10ObservedLocal",
        "title": "CID-10 observado no texto clinico (dataset interno)",
        "status": "active",
        "content": "complete",
        "date": dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "description": (
            "Conjunto observado automaticamente a partir do dataset interno; "
            "displays nao preenchidos."
        ),
        "concept": concepts,
    }


def write_bundle(bundle: dict, path: Path) -> None:
    path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    bundle = build_observed_cid10_bundle()
    out_main = REPO_ROOT / "cid10_data.json"
    out_alias = REPO_ROOT / "cid_10.json"
    write_bundle(bundle, out_main)
    write_bundle(bundle, out_alias)
    print(f"Generated {len(bundle['concept'])} CID-10 codes.")
    print(f"Written: {out_main}")
    print(f"Written: {out_alias}")


if __name__ == "__main__":
    main()

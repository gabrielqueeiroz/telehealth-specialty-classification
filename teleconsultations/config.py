"""Repository paths for ontology files and the private internal extract."""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CIAP2_JSON = REPO_ROOT / "ciap2_data.json"
INTERNAL_CSV = Path(
    os.environ.get(
        "TELECONSULTATIONS_INTERNAL_CSV",
        str(REPO_ROOT / "teleconsultations" / "internal" / "teleconsultations_internal.csv"),
    )
)
INTERNAL_PARQUET = Path(
    os.environ.get(
        "TELECONSULTATIONS_INTERNAL_PARQUET",
        str(REPO_ROOT / "teleconsultations" / "internal" / "teleconsultations_internal.parquet"),
    )
)
PROCESSED_DIR = REPO_ROOT / "teleconsultations" / "processed"
# Se no futuro existir CodeSystem FHIR para CID-10, apontar aqui:
OPTIONAL_CID10_JSON = REPO_ROOT / "cid10_data.json"

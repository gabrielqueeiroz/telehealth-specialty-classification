"""
Coleta idempotente de coleções Firestore para snapshot acadêmico.

Características:
- Incremental por watermark temporal (por coleção)
- Deduplicação por `doc_id` + timestamp de atualização
- Export em camadas: raw / internal / research
- Manifest de snapshot com checksums

Uso:
  python teleconsultations/collect_firestore_snapshot.py --service-account "serviceAccountKey.json"
  python teleconsultations/collect_firestore_snapshot.py --service-account "serviceAccountKey.json" --collections patients units
  python teleconsultations/collect_firestore_snapshot.py --service-account "serviceAccountKey.json" --full-refresh
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from pandas import json_normalize


DEFAULT_COLLECTIONS = [
    "teleconsultations",
    "patients",
    "units",
    "medicalSpecialties",
    "contributors",
]

# Compatibilidade com nomes antigos usados em notebooks/scripts.
COLLECTION_ALIASES = {
    "medical_specialties": "medicalSpecialties",
}

DEFAULT_TIME_CANDIDATES = [
    "updated_at",
    "updatedAt",
    "last_update",
    "lastUpdated",
    "registration_datetime",
    "created_at",
    "createdAt",
]

PII_DROP_TOKENS = [
    "name",
    "fullname",
    "email",
    "phone",
    "cellphone",
    "cpf",
    "rg",
    "document",
    "address",
    "birth",
]


@dataclass
class CollectionResult:
    collection: str
    n_fetched: int
    n_new_or_updated: int
    n_raw_after_merge: int
    watermark_field: str | None
    watermark_value: str | None
    raw_csv: Path
    internal_csv: Path
    research_csv: Path


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = (
        out.columns.astype(str)
        .str.strip()
        .str.replace(r"[^\w]+", "_", regex=True)
        .str.strip("_")
        .str.lower()
    )
    return out


def _to_iso_utc(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, pd.Timestamp):
        if value.tzinfo is None:
            value = value.tz_localize("UTC")
        return value.isoformat()
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.isoformat()
    txt = str(value).strip()
    if not txt:
        return None
    try:
        ts = pd.to_datetime(txt, errors="coerce", utc=True)
        if pd.isna(ts):
            return None
        return ts.isoformat()
    except Exception:
        return None


def _pick_watermark_field(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _sanitize_for_research(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    lowered = {c: c.lower() for c in df.columns}
    to_drop: list[str] = []
    for col, lower in lowered.items():
        if any(token in lower for token in PII_DROP_TOKENS):
            to_drop.append(col)
    out = df.drop(columns=sorted(set(to_drop)), errors="ignore").copy()
    return out, sorted(set(to_drop))


def _prepare_doc(record: dict[str, Any], *, doc_id: str, collection: str) -> dict[str, Any]:
    row = json_normalize(record or {}, sep="_")
    out = row.iloc[0].to_dict() if not row.empty else {}
    out["doc_id"] = doc_id
    out["_source_collection"] = collection
    out["_ingested_at"] = _now_utc_iso()
    return out


def _read_existing(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False, encoding="utf-8", encoding_errors="replace")


def _merge_idempotent(
    existing: pd.DataFrame,
    incoming: pd.DataFrame,
    *,
    watermark_field: str | None,
) -> pd.DataFrame:
    if existing.empty:
        base = incoming.copy()
    elif incoming.empty:
        base = existing.copy()
    else:
        base = pd.concat([existing, incoming], axis=0, ignore_index=True)

    if "doc_id" not in base.columns:
        return base.drop_duplicates().reset_index(drop=True)

    work = base.copy()
    if watermark_field and watermark_field in work.columns:
        ts = pd.to_datetime(work[watermark_field], errors="coerce", utc=True)
        work["_watermark_dt"] = ts
    else:
        work["_watermark_dt"] = pd.to_datetime(work.get("_ingested_at"), errors="coerce", utc=True)

    work = work.sort_values(by=["doc_id", "_watermark_dt"], ascending=[True, True], na_position="first")
    dedup = work.drop_duplicates(subset=["doc_id"], keep="last").drop(columns=["_watermark_dt"])
    dedup = dedup.reset_index(drop=True)
    return dedup


def _load_state(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"collections": {}, "last_run_at": None}
    return json.loads(path.read_text(encoding="utf-8"))


def _save_state(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _fetch_collection_docs(client: Any, collection: str) -> list[dict[str, Any]]:
    if collection == "teleconsultations":
        return _fetch_nested_teleconsultations(client)
    rows: list[dict[str, Any]] = []
    stream = client.collection(collection).stream()
    for snap in stream:
        rec = _prepare_doc(snap.to_dict(), doc_id=snap.id, collection=collection)
        rows.append(rec)
    return rows


def _fetch_nested_teleconsultations(client: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    patient_refs = client.collection("patients").list_documents(page_size=200)
    for patient_ref in patient_refs:
        patient_id = patient_ref.id
        tele_refs = patient_ref.collection("teleconsultations").list_documents(page_size=200)
        for tele_ref in tele_refs:
            tele_snap = tele_ref.get()
            rec = _prepare_doc(
                tele_snap.to_dict(),
                doc_id=tele_snap.id,
                collection="teleconsultations",
            )
            rec["patient_doc_id"] = patient_id
            rows.append(rec)
    return rows


def _filter_incremental(
    df: pd.DataFrame,
    *,
    watermark_field: str | None,
    previous_watermark_iso: str | None,
) -> pd.DataFrame:
    if df.empty or not watermark_field or watermark_field not in df.columns:
        return df
    if not previous_watermark_iso:
        return df
    prev = pd.to_datetime(previous_watermark_iso, errors="coerce", utc=True)
    if pd.isna(prev):
        return df
    ts = pd.to_datetime(df[watermark_field], errors="coerce", utc=True)
    mask = ts > prev
    # Mantém também linhas sem timestamp para não perder registros incompletos.
    return df[mask | ts.isna()].copy()


def collect_one_collection(
    *,
    client: Any,
    collection: str,
    base_dir: Path,
    state_entry: dict[str, Any] | None,
    full_refresh: bool,
    time_candidates: list[str],
) -> CollectionResult:
    raw_dir = base_dir / "raw"
    internal_dir = base_dir / "internal"
    research_dir = base_dir / "research"
    for d in (raw_dir, internal_dir, research_dir):
        d.mkdir(parents=True, exist_ok=True)

    raw_csv = raw_dir / f"{collection}_raw.csv"
    internal_csv = internal_dir / f"{collection}_internal.csv"
    research_csv = research_dir / f"{collection}_research.csv"

    fetched = _fetch_collection_docs(client, collection)
    fetched_df = pd.DataFrame(fetched)
    fetched_df = _standardize_columns(fetched_df) if not fetched_df.empty else fetched_df

    watermark_field = _pick_watermark_field(fetched_df, [x.lower() for x in time_candidates])
    previous_watermark = None if full_refresh else (state_entry or {}).get("watermark_value")
    incoming_df = _filter_incremental(
        fetched_df,
        watermark_field=watermark_field,
        previous_watermark_iso=previous_watermark,
    )

    existing_raw = pd.DataFrame() if full_refresh else _read_existing(raw_csv)
    merged_raw = _merge_idempotent(existing_raw, incoming_df, watermark_field=watermark_field)

    if not merged_raw.empty and watermark_field and watermark_field in merged_raw.columns:
        wm_series = pd.to_datetime(merged_raw[watermark_field], errors="coerce", utc=True).dropna()
        watermark_value = wm_series.max().isoformat() if len(wm_series) else None
    else:
        watermark_value = None

    # Internal mantém tudo que não seja metadado transitório.
    internal_df = merged_raw.copy()
    if "_ingested_at" in internal_df.columns:
        internal_df["_ingested_at"] = pd.to_datetime(
            internal_df["_ingested_at"], errors="coerce", utc=True
        ).astype("string")

    research_df, dropped_cols = _sanitize_for_research(internal_df)
    if dropped_cols:
        research_df["_research_dropped_columns"] = json.dumps(dropped_cols, ensure_ascii=False)

    merged_raw.to_csv(raw_csv, index=False, encoding="utf-8")
    internal_df.to_csv(internal_csv, index=False, encoding="utf-8")
    research_df.to_csv(research_csv, index=False, encoding="utf-8")

    return CollectionResult(
        collection=collection,
        n_fetched=int(len(fetched_df)),
        n_new_or_updated=int(len(incoming_df)),
        n_raw_after_merge=int(len(merged_raw)),
        watermark_field=watermark_field,
        watermark_value=watermark_value,
        raw_csv=raw_csv,
        internal_csv=internal_csv,
        research_csv=research_csv,
    )


def _build_manifest(
    *,
    output_path: Path,
    started_at: str,
    finished_at: str,
    results: list[CollectionResult],
) -> None:
    payload = {
        "started_at": started_at,
        "finished_at": finished_at,
        "collections": [],
    }
    for r in results:
        payload["collections"].append(
            {
                "collection": r.collection,
                "n_fetched": r.n_fetched,
                "n_new_or_updated": r.n_new_or_updated,
                "n_raw_after_merge": r.n_raw_after_merge,
                "watermark_field": r.watermark_field,
                "watermark_value": r.watermark_value,
                "files": {
                    "raw_csv": {"path": str(r.raw_csv), "sha256": _sha256(r.raw_csv)},
                    "internal_csv": {"path": str(r.internal_csv), "sha256": _sha256(r.internal_csv)},
                    "research_csv": {"path": str(r.research_csv), "sha256": _sha256(r.research_csv)},
                },
            }
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _get_firestore_client(service_account: Path) -> Any:
    import firebase_admin
    from firebase_admin import credentials, firestore

    if not firebase_admin._apps:
        cred = credentials.Certificate(str(service_account))
        firebase_admin.initialize_app(cred)
    return firestore.client()


def _resolve_collection_name(name: str) -> str:
    return COLLECTION_ALIASES.get(name, name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--service-account",
        type=Path,
        required=True,
        help="Caminho para JSON da service account do Firebase.",
    )
    parser.add_argument(
        "--collections",
        nargs="+",
        default=DEFAULT_COLLECTIONS,
        help="Coleções Firestore a coletar.",
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path("data"),
        help="Diretório base para camadas raw/internal/research.",
    )
    parser.add_argument(
        "--state-path",
        type=Path,
        default=Path("data") / "collection_state.json",
        help="Arquivo JSON de estado incremental.",
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=Path("data") / "collection_snapshot_manifest.json",
        help="Manifesto JSON do snapshot gerado.",
    )
    parser.add_argument(
        "--full-refresh",
        action="store_true",
        help="Ignora estado anterior e reconstrói os CSVs a partir da coleta atual.",
    )
    args = parser.parse_args()

    if not args.service_account.is_file():
        raise FileNotFoundError(f"Service account inexistente: {args.service_account}")

    started_at = _now_utc_iso()
    state = _load_state(args.state_path)
    client = _get_firestore_client(args.service_account)
    results: list[CollectionResult] = []

    for requested_collection in args.collections:
        collection = _resolve_collection_name(requested_collection)
        prev_entry = state.get("collections", {}).get(collection, {})
        result = collect_one_collection(
            client=client,
            collection=collection,
            base_dir=args.base_dir,
            state_entry=prev_entry,
            full_refresh=args.full_refresh,
            time_candidates=DEFAULT_TIME_CANDIDATES,
        )
        results.append(result)
        state.setdefault("collections", {})[collection] = {
            "watermark_field": result.watermark_field,
            "watermark_value": result.watermark_value,
            "last_run_at": _now_utc_iso(),
            "n_raw_after_merge": result.n_raw_after_merge,
        }
        print(
            f"[{collection}] fetched={result.n_fetched} "
            f"new_or_updated={result.n_new_or_updated} raw_total={result.n_raw_after_merge}"
        )
        if requested_collection != collection:
            print(f"  alias aplicado: {requested_collection} -> {collection}")

    finished_at = _now_utc_iso()
    state["last_run_at"] = finished_at
    _save_state(args.state_path, state)
    _build_manifest(
        output_path=args.manifest_path,
        started_at=started_at,
        finished_at=finished_at,
        results=results,
    )
    print(f"Estado incremental salvo em: {args.state_path}")
    print(f"Manifesto do snapshot salvo em: {args.manifest_path}")


if __name__ == "__main__":
    main()

"""Create a restricted dataset release package for undergraduate research students.

The release is intentionally written under data_mart/ (gitignored) and does not
publish raw/internal datasets. It packages research-layer tables and modeling
splits with metadata, checksums, and usage terms.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "data_mart/checkpoints/20260715_firestore_attempt"
DEFAULT_RELEASE_ROOT = ROOT / "data_mart/releases"

RESEARCH_TABLES = [
    "teleconsultations_research.csv",
    "patients_research.csv",
    "units_research.csv",
    "medicalSpecialties_research.csv",
    "contributors_research.csv",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def count_csv_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f)
        return max(sum(1 for _ in reader) - 1, 0)


def latest_split_dir(checkpoint: Path) -> Path:
    base = checkpoint / "derived/cohort_random_holdout"
    candidates = sorted([p for p in base.glob("split_*") if p.is_dir()])
    if not candidates:
        raise FileNotFoundError(f"No split_* directory found in {base}")
    return candidates[-1]


def copy_file(src: Path, dst: Path, records: list[dict[str, object]], release_root: Path) -> None:
    if not src.is_file():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    rel = dst.relative_to(release_root).as_posix()
    records.append(
        {
            "path": rel,
            "bytes": dst.stat().st_size,
            "sha256": sha256(dst),
            "rows": count_csv_rows(dst) if dst.suffix.lower() == ".csv" else None,
        }
    )


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.strip() + "\n", encoding="utf-8")


def build_public_example(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "case_id": "EXEMPLO_001",
            "registration_datetime": "2026-01-10T10:00:00Z",
            "specialty_label": "Cardiologia",
            "primary_text": "Paciente ficticio com hipertensao e dor toracica para avaliacao cardiologica.",
            "status_normalized": "completed",
        },
        {
            "case_id": "EXEMPLO_002",
            "registration_datetime": "2026-01-11T12:00:00Z",
            "specialty_label": "Dermatologia",
            "primary_text": "Caso sintetico de lesao cutanea pruriginosa em membro superior.",
            "status_normalized": "completed",
        },
        {
            "case_id": "EXEMPLO_003",
            "registration_datetime": "2026-01-12T09:30:00Z",
            "specialty_label": "Ortopedia e Traumatologia",
            "primary_text": "Texto artificial sobre dor no joelho apos entorse, sem dados reais.",
            "status_normalized": "completed",
        },
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--release-root", type=Path, default=DEFAULT_RELEASE_ROOT)
    parser.add_argument("--release-name", default="")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    checkpoint = args.checkpoint.resolve()
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    release_name = args.release_name or f"ic_{datetime.now(timezone.utc).strftime('%Y%m%d')}_restricted"
    release = (args.release_root / release_name).resolve()
    if release.exists():
        if not args.overwrite:
            raise FileExistsError(f"Release already exists: {release}")
        shutil.rmtree(release)

    records: list[dict[str, object]] = []

    # Restricted research layer.
    research_src = checkpoint / "firestore_snapshot/research"
    for file_name in RESEARCH_TABLES:
        src = research_src / file_name
        if src.is_file():
            copy_file(src, release / "restricted/research_tables" / file_name, records, release)

    # Restricted modeling split.
    split_src = latest_split_dir(checkpoint)
    modeling_dst = release / "restricted/modeling/cohort_random_holdout" / split_src.name
    for file_name in [
        "cohort_train.csv",
        "cohort_test.csv",
        "class_eligibility_and_split.csv",
        "split_assignments.csv",
        "split_meta.json",
    ]:
        copy_file(split_src / file_name, modeling_dst / file_name, records, release)

    # Metadata copied from checkpoint.
    for src, dst in [
        (checkpoint / "checkpoint_manifest.json", release / "metadata/source_checkpoint_manifest.json"),
        (
            checkpoint / "firestore_snapshot/collection_snapshot_manifest.json",
            release / "metadata/source_collection_snapshot_manifest.json",
        ),
        (checkpoint / "reports/checkpoint_delta_summary.csv", release / "metadata/checkpoint_delta_summary.csv"),
    ]:
        if src.is_file():
            copy_file(src, dst, records, release)

    public_example = release / "public_example/synthetic_teleconsultations_sample.csv"
    build_public_example(public_example)
    records.append(
        {
            "path": public_example.relative_to(release).as_posix(),
            "bytes": public_example.stat().st_size,
            "sha256": sha256(public_example),
            "rows": count_csv_rows(public_example),
        }
    )

    release_manifest = {
        "release_name": release_name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_checkpoint": str(checkpoint),
        "classification": "restricted_research_use",
        "intended_audience": "undergraduate research students with named access",
        "not_for_public_repository": True,
        "contains_clinical_free_text": True,
        "requires_lgpd_ethics_review_before_external_sharing": True,
        "files": records,
    }
    write_text(
        release / "metadata/RELEASE_MANIFEST.json",
        json.dumps(release_manifest, ensure_ascii=False, indent=2),
    )

    checksums = "\n".join(f"{r['sha256']}  {r['path']}" for r in records)
    write_text(release / "metadata/CHECKSUMS_SHA256.txt", checksums)

    write_text(
        release / "README.md",
        f"""
# Data mart restrito para IC — {release_name}

Este pacote foi preparado para alunos de iniciacao cientifica com acesso nominal e controlado.
Nao publicar em GitHub, releases publicas, anexos de artigo ou pastas abertas.

## Estrutura

- `restricted/research_tables/`: tabelas da camada `research` do snapshot Firestore.
- `restricted/modeling/`: coorte de modelagem e split random holdout derivados do checkpoint.
- `metadata/`: manifestos, checksums e delta da coleta.
- `agreements/`: termo de uso e confidencialidade.
- `public_example/`: amostra sintetica sem dados reais, segura para demonstracoes.

## Uso recomendado

1. O orientador libera acesso nominal ao diretorio.
2. O aluno trabalha sempre em copia local ou ambiente institucional controlado.
3. Nenhum arquivo de `restricted/` deve ser reenviado, versionado ou compartilhado.
4. Resultados publicados devem conter apenas metricas agregadas e exemplos sinteticos.

## Arquivo principal de modelagem

Use `restricted/modeling/cohort_random_holdout/{split_src.name}/cohort_train.csv` e
`restricted/modeling/cohort_random_holdout/{split_src.name}/cohort_test.csv`.

Esses arquivos contem `primary_text`; portanto, ainda exigem cuidado por possivel PII digitada no texto livre.
""",
    )

    write_text(
        release / "DATA_DICTIONARY.md",
        """
# Dicionario de dados resumido

## Unidade de analise

Uma linha em `cohort_train.csv` ou `cohort_test.csv` representa uma teleconsulta elegivel para classificacao de especialidade.

## Campos principais de modelagem

- `case_id`: identificador tecnico da teleconsulta. Tratar como pseudonimo restrito.
- `teleconsultation_id`: identificador tecnico original. Nao divulgar em materiais publicos.
- `registration_datetime`: data/hora de registro normalizada.
- `specialty_label`: especialidade alvo usada como rotulo supervisionado.
- `primary_text`: texto clinico concatenado a partir dos campos livres da solicitacao.
- `status_normalized`: status operacional normalizado.

## Tabelas research

As tabelas em `restricted/research_tables/` derivam da camada `research` do coletor. Colunas com tokens obvios de PII foram removidas automaticamente, mas o texto livre ainda pode conter informacao sensivel.
""",
    )

    write_text(
        release / "agreements/TERMO_USO_CONFIDENCIALIDADE.md",
        """
# Termo de uso e confidencialidade — dataset de IC

Ao acessar este pacote, o aluno concorda em:

1. Usar os dados apenas no projeto de pesquisa autorizado.
2. Nao copiar, publicar, versionar ou redistribuir arquivos do diretorio `restricted/`.
3. Nao tentar reidentificar pacientes, profissionais, unidades ou atendimentos.
4. Nao inserir trechos de texto clinico real em artigos, slides, repositorios ou prompts publicos.
5. Reportar imediatamente qualquer suspeita de identificador pessoal residual.
6. Publicar apenas metricas agregadas, tabelas anonimizadas e exemplos sinteticos.

O acesso deve ser nominal, temporario e revogavel pelo orientador/responsavel pelo projeto.
""",
    )

    write_text(
        release / "DO_NOT_UPLOAD_TO_GIT.txt",
        """
Este pacote contem dados restritos de pesquisa.
Nao subir para Git, GitHub, Google Drive publico, releases, anexos de artigo ou sistemas sem controle de acesso.
""",
    )

    print(f"[ok] Release criada: {release}")
    print(f"[ok] Manifesto: {release / 'metadata/RELEASE_MANIFEST.json'}")
    print(f"[ok] Checksums: {release / 'metadata/CHECKSUMS_SHA256.txt'}")


if __name__ == "__main__":
    main()

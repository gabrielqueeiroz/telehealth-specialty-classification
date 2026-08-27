"""Diff ontologias do banco (hipoteses_diagnosticas) vs CodeSystems FHIR BRCIAP2/BRCID10."""

from __future__ import annotations

import json
import os
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd

try:
    from dotenv import load_dotenv
except ImportError:  # optional
    def load_dotenv(*_a, **_k):  # type: ignore
        env = REPO / ".env"
        if not env.is_file():
            return False
        for line in env.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
        return True

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data_pg" / "analytics" / "ontology_diff"
OUT.mkdir(parents=True, exist_ok=True)


def _norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s or ""))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def _norm_cid(code: str) -> str:
    """BRCID10 usa forma compacta (M545); o banco usa pontuada (M54.5)."""
    c = str(code or "").strip().upper().replace(" ", "").replace(".", "")
    return c


def _norm_ciap(code: str) -> str:
    return str(code or "").strip().upper()


def load_codesystem(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    out: dict[str, str] = {}
    for c in data.get("concept") or []:
        code = str(c.get("code") or "").strip()
        if not code:
            continue
        out[code] = str(c.get("display") or "").strip()
    return out


def load_db_catalog() -> tuple[pd.DataFrame, str]:
    load_dotenv(REPO / ".env")
    try:
        import psycopg2

        conn = psycopg2.connect(
            host=os.environ["PGHOST"],
            port=os.environ.get("PGPORT", "5432"),
            user=os.environ["PGUSER"],
            password=os.environ["PGPASSWORD"],
            dbname=os.environ["PGDATABASE"],
            connect_timeout=15,
        )
        cat = pd.read_sql(
            """
            SELECT id, tipo, codigo, descricao, criado_em, atualizado_em
            FROM hipoteses_diagnosticas
            """,
            conn,
        )
        uso = pd.read_sql(
            """
            SELECT "A" AS hipotese_diagnostica_id, "B" AS solicitacao_id
            FROM "_HipoteseDiagnosticaToSolicitacaoConsulta"
            """,
            conn,
        )
        conn.close()
        merged = cat.merge(
            uso.groupby("hipotese_diagnostica_id").size().rename("n_usos").reset_index(),
            left_on="id",
            right_on="hipotese_diagnostica_id",
            how="left",
        )
        merged = merged.drop(columns=["hipotese_diagnostica_id"], errors="ignore")
        merged["n_usos"] = merged["n_usos"].fillna(0).astype(int)
        return merged, "postgres_live"
    except Exception as exc:  # noqa: BLE001
        cat = pd.read_csv(REPO / "data_pg/internal/hipoteses_diagnosticas_internal.csv")
        uso = pd.read_csv(REPO / "data_pg/internal/hipoteses_solicitacao_internal.csv")
        cat = cat.merge(
            uso.groupby("hipotese_diagnostica_id").size().rename("n_usos").reset_index(),
            left_on="id",
            right_on="hipotese_diagnostica_id",
            how="left",
        ).drop(columns=["hipotese_diagnostica_id"], errors="ignore")
        cat["n_usos"] = cat["n_usos"].fillna(0).astype(int)
        return cat, f"internal_csv_fallback ({exc.__class__.__name__}: {exc})"


def diff_one(
    *,
    tipo: str,
    cat: pd.DataFrame,
    cs: dict[str, str],
    norm_code,
) -> dict:
    sub = cat[cat["tipo"].astype(str).str.upper().str.replace("-", "") == tipo].copy()
    sub["code_norm"] = sub["codigo"].map(norm_code)
    cs_norm = {norm_code(k): (k, v) for k, v in cs.items()}

    db_codes = set(sub["code_norm"]) - {""}
    cs_codes = set(cs_norm.keys()) - {""}

    in_both = sorted(db_codes & cs_codes)
    only_db = sorted(db_codes - cs_codes)
    only_cs = sorted(cs_codes - db_codes)

    label_mismatch = []
    for code in in_both:
        db_rows = sub[sub["code_norm"] == code]
        db_desc = str(db_rows.iloc[0]["descricao"])
        cs_code, cs_disp = cs_norm[code]
        if _norm_text(db_desc) != _norm_text(cs_disp):
            label_mismatch.append(
                {
                    "codigo": code,
                    "descricao_banco": db_desc,
                    "display_codesystem": cs_disp,
                    "n_usos": int(db_rows["n_usos"].sum()),
                }
            )

    only_db_rows = (
        sub[sub["code_norm"].isin(only_db)][
            ["tipo", "codigo", "descricao", "n_usos"]
        ]
        .sort_values(["n_usos", "codigo"], ascending=[False, True])
        .to_dict(orient="records")
    )

    used = sub[sub["n_usos"] > 0]
    used_ok = int(used["code_norm"].isin(cs_codes).sum())
    used_bad = used[~used["code_norm"].isin(cs_codes)]

    return {
        "tipo": tipo,
        "n_catalogo_banco": int(len(sub)),
        "n_codesystem": int(len(cs)),
        "n_intersecao": len(in_both),
        "n_so_banco": len(only_db),
        "n_so_codesystem": len(only_cs),
        "cobertura_catalogo_pct": round(100 * len(in_both) / len(db_codes), 1) if db_codes else None,
        "n_usos_total": int(sub["n_usos"].sum()),
        "n_codigos_usados": int(used["code_norm"].nunique()),
        "n_usos_validos_cs": int(used.loc[used["code_norm"].isin(cs_codes), "n_usos"].sum()),
        "n_codigos_usados_fora_cs": int(used_bad["code_norm"].nunique()),
        "n_label_mismatch": len(label_mismatch),
        "only_db": only_db_rows,
        "only_cs_sample": [
            {"codigo": cs_norm[c][0], "display": cs_norm[c][1]} for c in only_cs[:30]
        ],
        "label_mismatch": label_mismatch,
        "used_outside_cs": used_bad[["codigo", "descricao", "n_usos"]]
        .sort_values("n_usos", ascending=False)
        .to_dict(orient="records"),
    }


def main() -> None:
    ciap_cs = load_codesystem(REPO / "CodeSystem-BRCIAP2.json")
    cid_cs = load_codesystem(REPO / "CodeSystem-BRCID10.json")
    cat, source = load_db_catalog()

    tipos = sorted(cat["tipo"].dropna().astype(str).unique().tolist())
    ciap = diff_one(tipo="CIAP2", cat=cat, cs=ciap_cs, norm_code=_norm_ciap)
    cid = diff_one(tipo="CID10", cat=cat, cs=cid_cs, norm_code=_norm_cid)

    pd.DataFrame(ciap["only_db"]).to_csv(OUT / "ciap2_so_no_banco.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(cid["only_db"]).to_csv(OUT / "cid10_so_no_banco.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(ciap["label_mismatch"]).to_csv(
        OUT / "ciap2_label_mismatch.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(cid["label_mismatch"]).to_csv(
        OUT / "cid10_label_mismatch.csv", index=False, encoding="utf-8-sig"
    )

    # also dump catalog snapshot used
    cat.to_csv(OUT / "hipoteses_diagnosticas_snapshot.csv", index=False, encoding="utf-8-sig")

    lines = [
        "# Diff ontologias — banco vs CodeSystems FHIR",
        "",
        f"- Fonte do catálogo: `{source}`",
        f"- Tabela: `hipoteses_diagnosticas` (tipos no banco: {tipos})",
        f"- Uso: junção com `hipoteses_solicitacao`",
        f"- CodeSystem CIAP-2: `{len(ciap_cs)}` conceitos (`CodeSystem-BRCIAP2.json`, url SES-GO / MS)",
        f"- CodeSystem CID-10: `{len(cid_cs)}` conceitos (`CodeSystem-BRCID10.json`)",
        "",
        "## Resumo",
        "",
        "| Ontologia | Catálogo banco | CodeSystem | Interseção | Só no banco | Só no CS | Cobertura do catálogo | Códigos usados | Usos fora do CS | Labels divergentes |",
        "|-----------|---------------:|-----------:|-----------:|------------:|---------:|----------------------:|---------------:|----------------:|-------------------:|",
    ]
    for d in (ciap, cid):
        lines.append(
            f"| {d['tipo']} | {d['n_catalogo_banco']} | {d['n_codesystem']} | {d['n_intersecao']} | "
            f"{d['n_so_banco']} | {d['n_so_codesystem']} | {d['cobertura_catalogo_pct']}% | "
            f"{d['n_codigos_usados']} | {d['n_codigos_usados_fora_cs']} | {d['n_label_mismatch']} |"
        )

    lines += [
        "",
        "## Leitura",
        "",
        "- O banco **não** carrega a ontologia completa: é um **subconjunto operacional** (hipóteses cadastradas).",
        "- `só no CS` é esperado (catálogo reduzido vs. CodeSystem nacional completo).",
        "- `só no banco` = código em uso/cadastro que **não existe** no CodeSystem de referência (atenção).",
        "- `labels divergentes` = mesmo código, descrição diferente (ortografia/versão).
        "- Formato CID-10: o banco usa ponto (`M54.5`); o CodeSystem BRCID10 usa forma compacta (`M545`). O diff normaliza isso."",
        "",
        "### CIAP-2 — códigos só no banco",
        "",
    ]
    if ciap["only_db"]:
        lines.append("| codigo | descricao_banco | n_usos |")
        lines.append("|--------|-----------------|-------:|")
        for r in ciap["only_db"]:
            lines.append(f"| {r['codigo']} | {r['descricao']} | {r['n_usos']} |")
    else:
        lines.append("Nenhum.")

    lines += ["", "### CID-10 — códigos só no banco", ""]
    if cid["only_db"]:
        lines.append("| codigo | descricao_banco | n_usos |")
        lines.append("|--------|-----------------|-------:|")
        for r in cid["only_db"]:
            lines.append(f"| {r['codigo']} | {r['descricao']} | {r['n_usos']} |")
    else:
        lines.append("Nenhum.")

    lines += ["", "### CIAP-2 — labels divergentes (amostra)", ""]
    if ciap["label_mismatch"]:
        lines.append("| codigo | banco | codesystem | n_usos |")
        lines.append("|--------|-------|------------|-------:|")
        for r in ciap["label_mismatch"][:25]:
            lines.append(
                f"| {r['codigo']} | {r['descricao_banco']} | {r['display_codesystem']} | {r['n_usos']} |"
            )
        if len(ciap["label_mismatch"]) > 25:
            lines.append(f"| ... | (+{len(ciap['label_mismatch'])-25} no CSV) | | |")
    else:
        lines.append("Nenhum.")

    lines += ["", "### CID-10 — labels divergentes (amostra)", ""]
    if cid["label_mismatch"]:
        lines.append("| codigo | banco | codesystem | n_usos |")
        lines.append("|--------|-------|------------|-------:|")
        for r in cid["label_mismatch"][:25]:
            lines.append(
                f"| {r['codigo']} | {r['descricao_banco']} | {r['display_codesystem']} | {r['n_usos']} |"
            )
        if len(cid["label_mismatch"]) > 25:
            lines.append(f"| ... | (+{len(cid['label_mismatch'])-25} no CSV) | | |")
    else:
        lines.append("Nenhum.")

    lines += [
        "",
        "## Artefatos",
        "",
        f"- `{OUT.relative_to(REPO).as_posix()}/ciap2_so_no_banco.csv`",
        f"- `{OUT.relative_to(REPO).as_posix()}/cid10_so_no_banco.csv`",
        f"- `{OUT.relative_to(REPO).as_posix()}/ciap2_label_mismatch.csv`",
        f"- `{OUT.relative_to(REPO).as_posix()}/cid10_label_mismatch.csv`",
        "",
        "## Nota sobre a dissertação (Firestore / experimentos)",
        "",
        "Nos experimentos de especialidade a ontologia CIAP-2 vem de `ciap2_data.json` / `ciap2.py` "
        "(extração no `primary_text`), não desta tabela Postgres. CID-10 é opcional e em geral "
        "**não** entra no pipeline final de especialidade (`include_cid10=False`).",
        "",
    ]

    report = REPO / "docs" / "ONTOLOGY_DIFF_CODESYSTEM.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    print(f"[ok] source={source}")
    print(f"[ok] tipos={tipos}")
    print(f"[ok] report={report}")
    print(json.dumps({k: {kk: vv for kk, vv in d.items() if not isinstance(vv, list)} for k, d in {"ciap": ciap, "cid": cid}.items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

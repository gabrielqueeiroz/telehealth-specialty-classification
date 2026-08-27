"""Métricas parciais a partir de raw_outputs do benchmark SLM."""
from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    u = a | b
    return len(a & b) / len(u) if u else 1.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path(
            "teleconsultations/processed/experiments/"
            "slm_benchmark_v2_stable_20260520_162846"
        ),
    )
    parser.add_argument("--model-id", default="qwen2.5_3b_q4")
    args = parser.parse_args()

    root = args.run_dir / "by_model" / args.model_id / "raw_outputs"
    files = sorted(root.glob("*.json"))
    rows = []
    by_case: dict[str, list[set[str]]] = defaultdict(list)

    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        p = d.get("parsed", {})
        case, run_s = f.stem.rsplit("_run", 1)
        run = int(run_s)
        resp = d.get("response", "")
        is_err = int(resp.startswith("REQUEST_"))
        ciap = set(p.get("ciap_codes", []))
        rows.append(
            {
                "case_id": case,
                "run": run,
                "valid_json": p.get("valid_json", 0),
                "has_field": p.get("has_required_field", 0),
                "n_valid": p.get("n_codes_valid_ciap", 0),
                "n_raw": p.get("n_codes_raw", 0),
                "halluc": p.get("n_hallucinated_any", 0),
                "cid10": p.get("n_cid10_like", 0),
                "inv_fmt": p.get("n_invalid_format", 0),
                "not_ont": p.get("n_not_in_ontology", 0),
                "is_err": is_err,
            }
        )
        by_case[case].append(ciap)

    n = len(rows)
    expected = 360
    n_cases = len(by_case)

    print("=== PROGRESSO ===")
    print(f"Modelo: {args.model_id}")
    print(f"Inferências: {n}/{expected} ({100 * n / expected:.1f}%)")
    print(f"Casos com >=1 run: {n_cases}/120")
    if not rows:
        return

    valid_json = sum(r["valid_json"] for r in rows) / n
    has_field = sum(r["has_field"] for r in rows) / n
    ciap_valid = sum(1 for r in rows if r["n_raw"] == 0 or r["n_valid"] == r["n_raw"]) / n
    halluc = sum(1 for r in rows if r["halluc"] > 0) / n
    cid10 = sum(1 for r in rows if r["cid10"] > 0) / n
    inv = sum(1 for r in rows if r["inv_fmt"] > 0) / n
    ont = sum(1 for r in rows if r["not_ont"] > 0) / n
    fail = sum(r["is_err"] for r in rows) / n
    empty = sum(1 for r in rows if r["n_raw"] == 0) / n

    jacs: list[float] = []
    exact = 0
    complete_cases = 0
    for sets in by_case.values():
        if len(sets) == 3:
            complete_cases += 1
            pairs = list(itertools.combinations(sets, 2))
            jacs.append(sum(jaccard(a, b) for a, b in pairs) / len(pairs))
            if all(s == sets[0] for s in sets):
                exact += 1

    print()
    print("=== MÉTRICAS PARCIAIS ===")
    print(f"JSON válido:              {valid_json:.1%}")
    print(f"Campo ciap_codes:         {has_field:.1%}")
    print(f"CIAP válidos (todos):     {ciap_valid:.1%}")
    print(f"Respostas vazias ([]):    {empty:.1%}")
    print(f"Alucinação (qualquer):    {halluc:.1%}")
    print(f"  - CID-10-like:          {cid10:.1%}")
    print(f"  - formato inválido:     {inv:.1%}")
    print(f"  - fora ontologia:       {ont:.1%}")
    print(f"Falha/timeout:            {fail:.1%}")
    if jacs:
        print(f"Jaccard médio (3 runs):   {sum(jacs) / len(jacs):.3f}  (n={complete_cases} casos)")
        print(f"Consenso exato (3 runs):  {exact / complete_cases:.1%}")
    else:
        print("Consistência:             aguardando casos com 3 runs")

    cnt: Counter[str] = Counter()
    for sets in by_case.values():
        for s in sets:
            for c in s:
                cnt[c] += 1
    print()
    print("Top 10 códigos CIAP (pós-filtro):")
    for code, c in cnt.most_common(10):
        print(f"  {code}: {c}")


if __name__ == "__main__":
    main()

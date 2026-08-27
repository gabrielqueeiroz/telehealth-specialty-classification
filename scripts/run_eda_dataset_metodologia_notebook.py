"""Executa células de código do notebook EDA (sem dependência de nbformat/nbconvert)."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")

    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo))
    nb_path = repo / "eda" / "eda_dataset_metodologia_dissertacao.ipynb"
    raw = json.loads(nb_path.read_text(encoding="utf-8"))

    def display(obj):  # noqa: A001 — compativel com notebooks Jupyter
        if hasattr(obj, "to_string"):
            print(obj.to_string())
        else:
            print(obj)

    ns: dict = {"__name__": "__main__", "__file__": str(nb_path), "display": display}
    for i, cell in enumerate(raw.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if not src.strip():
            continue
        print(f"\n--- cell {i} ---\n")
        exec(compile(src, f"{nb_path.name}:cell_{i}", "exec"), ns, ns)
    print("\nConcluido. Artefatos em teleconsultations/processed/eda_v2/dissertation_dataset_profile/")


if __name__ == "__main__":
    main()

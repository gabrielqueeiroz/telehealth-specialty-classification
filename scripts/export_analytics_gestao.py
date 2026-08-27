"""Regenera a camada analytics de gestão + Painel Executivo (sem recolher do Postgres)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from teleconsultations.collect_postgres_snapshot import (  # noqa: E402
    DEFAULT_BASE_DIR,
    export_analytics,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR)
    parser.add_argument("--analytics-stamp", type=str, default=None)
    args = parser.parse_args()
    meta = export_analytics(args.base_dir, stamp=args.analytics_stamp)
    outs = meta.get("outputs", {})
    print(f"[ok] camada gestao regenerada: {args.base_dir / 'analytics' / 'latest'}")
    print(f"[ok] outputs={len(outs)} stamp={meta.get('snapshot_stamp')}")
    for key in (
        "painel_executivo_latest",
        "painel_executivo",
        "painel_executivo_error",
        "painel_executivo_repo_root",
        "gestao_workbook_latest",
        "gestao_workbook_error",
    ):
        if key in outs:
            print(f"  {key}={outs[key]}")


if __name__ == "__main__":
    main()

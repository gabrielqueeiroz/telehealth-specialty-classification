"""Import a local PDF for an allowlisted registry document.

Usage:
  python -m rag.acquire --document-id <id> --file <local.pdf>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rag.acquire import AcquisitionError, import_local_document


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Copy a local PDF into rag/raw/<document_id>/ for an approved "
            "registry source. Does not download URLs."
        )
    )
    parser.add_argument("--document-id", required=True, help="Registry document_id")
    parser.add_argument(
        "--file",
        required=True,
        type=Path,
        help="Path to a locally obtained PDF (not a URL)",
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=None,
        help="Registry YAML (default: rag/sources/registry.yaml)",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Repository root used to place rag/raw/ (default: this checkout)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing artifact that has a different SHA-256",
    )
    args = parser.parse_args(argv)
    try:
        result = import_local_document(
            args.document_id,
            args.file,
            registry_path=args.registry,
            repo_root=args.repo_root,
            force=args.force,
        )
    except AcquisitionError as exc:
        print(f"acquisition error: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "document_id": result.document_id,
                "destination": result.destination,
                "sha256": result.sha256,
                "size_bytes": result.size_bytes,
                "source_url": result.source_url,
                "status": result.status,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

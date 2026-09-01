"""Validate the committed registry: ``python -m rag.sources``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rag.sources.validation import (
    DEFAULT_REGISTRY_PATH,
    RegistryError,
    load_registry,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate the official-document source registry (no downloads)."
    )
    parser.add_argument(
        "registry",
        nargs="?",
        type=Path,
        default=DEFAULT_REGISTRY_PATH,
        help="Path to registry YAML (default: rag/sources/registry.yaml)",
    )
    args = parser.parse_args(argv)
    try:
        registry = load_registry(args.registry)
    except RegistryError as exc:
        print(exc, file=sys.stderr)
        return 1
    eligible = registry.acquisition_eligible()
    print(
        f"OK: {len(registry.documents)} document(s), "
        f"{len(eligible)} eligible for acquisition "
        f"(registry_version={registry.registry_version})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

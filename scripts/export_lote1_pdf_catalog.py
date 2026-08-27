"""Backward-compatible entry point for lote 1 catalog export."""

from export_lote_pdf_catalog import export_lote_catalog


def main() -> None:
    export_lote_catalog(1)


if __name__ == "__main__":
    main()

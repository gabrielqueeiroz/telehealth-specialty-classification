"""Atalho: tabela RF sem demog (usa build_prfn_fallback_tables)."""
from build_prfn_fallback_tables import main

if __name__ == "__main__":
    import sys

    sys.argv = [sys.argv[0], "RF_sem_demog"]
    main()

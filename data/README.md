# Data layout

The original telehealth dataset used in this research **cannot be distributed**. It contains identifiable patient information and clinical free text from a private Brazilian teleconsultation service.

## What is in this public repository

- [`synthetic/`](synthetic/) — clearly labeled **synthetic** examples for documentation and tests. These are not real records and were not sampled from the private dataset.

## What is required to rerun the experiments (private)

Experiment scripts expect a local, non-public extract. Typical paths (gitignored):

| Path | Role |
|------|------|
| `teleconsultations/internal/teleconsultations_internal.csv` | Internal research extract used by dataset builders |
| `data/internal/` | Parallel internal snapshot (same sensitivity class) |
| `teleconsultations/processed/experiments/cohort_random_holdout/split_20260529_193236/` | Stratified holdout CSVs (`cohort_train.csv`, `cohort_test.csv`) |

Override the internal CSV with `TELECONSULTATIONS_INTERNAL_CSV` if needed (see `.env.example`).

Do not add real teleconsultation text, identifiers, or database dumps to git.

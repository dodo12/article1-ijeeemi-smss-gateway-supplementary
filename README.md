# Supplementary material — Article 1 (IJEEEMI)

Reproducibility material for the software-emulation study of a
Raspberry Pi–Arduino–SIM800L SMS gateway for hospital maintenance
notifications.

## Contents

- `analysis_package/`
  - `analysis/` — analysis and figure-generation scripts (`analysis.py`, `figs.py`);
  - `tables/` — result tables and verification outputs (CSV, JSON);
  - `figures/` — figures 1–5 (PNG).
- `synthetic_data_package/`
  - `data/` — synthetic message events, performance summary, scenario
    parameters, event arrivals, facility profiles, data dictionary;
  - `scripts/generate_synthetic_data.py` — dataset generator;
  - `README.md` — dataset description and provenance statement.

## Data provenance

All records in `synthetic_data_package/` are **synthetic simulation outputs**
produced by a stochastic model with explicit illustrative assumptions. They
were not collected in a hospital, from patients, from hospital staff, or from a
physical SIM800L/GSM network. See `synthetic_data_package/README.md` for the
full statement, assumptions and limitations.

# risk-lab

## About

A learning lab for financial risk methods, built step by step in Python
(numpy, pandas, scipy, matplotlib). Each module covers one idea and is written
to be read and re-run, with plain-language explanations alongside the code.

## Modules

| Module | Topic | Status |
|--------|-------|--------|
| R0 | [Synthetic trading book and market value by desk](risklab/r0/README.md) | done |
| R1 | TBD | planned |
| R2 | TBD | planned |
| R3 | TBD | planned |
| R4 | TBD | planned |
| R5 | TBD | planned |
| R6 | TBD | planned |

Each module will have its own folder and its own README.

## How to run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then run a module from the repo root, e.g. `python -m risklab r0`, and the
tests with `python -m pytest`. See each module's README for its exact command.

The standalone demo `fx_var_demo.py <path-to-daily.csv>` needs the full public
FX CSV.

## Data

Synthetic or public data only.

- **Synthetic:** generated in code, with fixed random seeds where results need
  to be reproducible.
- **Public:** openly published datasets, with the source named in the script
  and the module README. Small trimmed snapshots that modules need to run
  offline are committed under `data/public/`, with source, download date and
  checksum in `data/public/SOURCE.md` (e.g. the Federal Reserve H.10 FX rates
  used by R0). Larger raw files are not committed; scripts take the path as
  an argument (e.g. `fx_var_demo.py`).
- **Positions and portfolios** are always made up, never real.

No private or proprietary data is used or stored. `data/private/` and `.env`
are git-ignored as a safeguard.

## Limitations

- Results come from synthetic data and simplified models; they illustrate
  methods and are not calibrated to real markets.
- Not investment advice and not production risk software.
- Model assumptions (e.g. distribution shapes, stationarity) are stated per
  module and may not hold in practice.

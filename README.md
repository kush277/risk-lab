# risk-lab

## About

A learning lab for financial risk methods, built step by step in Python
(numpy, pandas, scipy, matplotlib). Each module covers one idea and is written
to be read and re-run, with plain-language explanations alongside the code.

## Modules

| Module | Topic | Status |
|--------|-------|--------|
| R0 | TBD | planned |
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

Then run a module's script from the repo root, e.g.
`python fx_var_demo.py <path-to-daily.csv>` (the demo needs the public FX CSV).
See each module's README for its exact command.

## Data

Synthetic or public data only.

- **Synthetic:** generated in code, with fixed random seeds where results need
  to be reproducible.
- **Public:** openly published datasets, with the source named in the script
  and the module README. Public data files are not committed; scripts take the
  file path as an argument. For example, `fx_var_demo.py` reads the Federal
  Reserve H.10 daily FX rates.
- **Positions and portfolios** are always made up, never real.

No private or proprietary data is used or stored. `data/private/` and `.env`
are git-ignored as a safeguard.

## Limitations

- Results come from synthetic data and simplified models; they illustrate
  methods and are not calibrated to real markets.
- Not investment advice and not production risk software.
- Model assumptions (e.g. distribution shapes, stationarity) are stated per
  module and may not hold in practice.

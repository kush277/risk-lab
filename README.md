# risk-lab

All positions and market data are synthetic, except FX spot from the Fed H.10 release. Not affiliated with any employer.

## About

A learning lab for financial risk methods, built step by step in Python
(numpy, pandas, scipy, matplotlib). Each module covers one idea and is written
to be read and re-run, with plain-language explanations alongside the code.

## Modules

| Module | Topic | Status |
|--------|-------|--------|
| R0 | [Synthetic trading book and market value by desk](risklab/r0/README.md) | done |
| R1 | [Sensitivities and limits](risklab/r1/README.md) | done |
| R2 | [Value at Risk, Expected Shortfall and Stressed VaR](risklab/r2/README.md) | done |
| R2.1 | [Dashboard export](risklab/dashboard/README.md) | done |
| R3 | TBD | planned |
| R4 | TBD | planned |
| R5 | TBD | planned |
| R6 | TBD | planned |

Each module will have its own folder and its own README.

## How to run

Needs Python 3.12 or newer (`python3 --version`). Library versions are
pinned in `requirements.txt`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then run a module from the repo root, e.g. `python -m risklab r0`, and the
tests with `python -m pytest`. See each module's README for its exact command.

`python -m risklab dashboard` writes the data files for the Treasury market
risk dashboard from the latest R1 and R2 results (see
[risklab/dashboard/README.md](risklab/dashboard/README.md)).

The standalone demo `sandbox/fx_var_demo.py <path-to-daily.csv>` needs the
full public FX CSV. No module depends on it.

## R0: Synthetic trading book and market value by desk

Ticket: [tickets/R0.md](tickets/R0.md) · Details: [risklab/r0/README.md](risklab/r0/README.md)

### What it does

Builds one made-up trading book for a made-up Indian bank ("Synthetic Bank
Ltd"). The book has 25 positions across four Treasury desks (Rates, Credit,
FX, Equity). R0 checks the book row by row, prices every position and prints
market value in INR crore by desk and in total. Every later module (R1–R6)
runs on this same book.

- **Bonds** (G-secs, T-bills, corporate bonds) are priced from coupon,
  maturity and yield, never from a stored price, so R1 can move a yield and
  reprice.
- **FX** uses USD and EUR rates from the public Fed H.10 release. A small,
  checksummed snapshot is kept in `data/public/`, so R0 runs offline.
- **Everything else** (positions, yields, equity prices) is synthetic,
  generated once from a fixed seed and labelled `SYNTHETIC`.
- **Bad data stops the run.** If any row has a missing desk, an unknown
  instrument or no market data, R0 prints no numbers. It lists each bad row by
  line number and trade_id instead.

### How to run

From the repo root, after the setup above:

```bash
python -m risklab r0
```

```bash
python -m pytest
```

The 25 tests are grouped by the ticket's acceptance criteria (AC1–AC8). They
include a G-sec priced by hand that must agree with the code to ₹0.01 cr.

### Sample output

```
R0 - Market value by desk (SYNTHETIC book, Synthetic Bank Ltd Treasury)
As-of date   : 2026-11-23
Seed         : 2026
FX snapshot  : data/public/h10_fx_2026-11-23.csv (Fed H.10, sha256 f546721d1f1d)
FX used      : USD/INR 92.9100   EUR/INR 101.2202   (source FED_H10)
Other prices : SYNTHETIC (data/synthetic/market_data.csv)

Desk       Positions     MV (INR cr)
------------------------------------
Rates             10        3,917.35
Credit             6        1,551.64
FX                 3        1,798.53
Equity             6          405.00
------------------------------------
Total             25        7,672.52

Bonds at full (dirty) price; FX = INR value of the currency amount; shorts are negative.
```

### Assumptions

- **As-of date and seed:** as-of date 2026-11-23, the last date in the H.10
  snapshot with both USD and EUR rates. Seed 2026. Both are set in
  `config/run.yaml`.
- **G-secs:** pay coupons twice a year and count days on 30E/360.
- **Corporate bonds:** pay once a year and count days on ACT/365.
- **T-bills:** price = 100 / (1 + yield × days / 365), the RBI formula.
- **Bond market value:** full (dirty) price, which includes accrued interest.
  Settlement is on the as-of date itself.
- **FX market value:** the INR value of the currency held. The book is long
  USD 150m and long EUR 40m.
- **Synthetic yields:**
  - G-sec and T-bill yields sit on a smooth curve (about 6.4% at 1 year
    rising to 7.1% at 30 years), plus a small seeded wobble of about 3 bp.
  - Corporate yields add a credit spread: 60–90 bp for AAA, 130–180 bp for AA.
- **Sizes:** follow the ticket's sizing guide.
  - Rates: about ₹4,000 cr long face, plus one ₹140 cr short.
  - Credit: ₹1,500 cr face.
  - Equity: about ₹400 cr.
- **Names:** every security name is made up (e.g. `GS_2033_718`, `EQ_BANK_01`).

### Limitations

- **One date only:** market data exists only for 2026-11-23. Any other date
  stops with "no market data".
- **FX rate source:** H.10 is a New York noon rate. An Indian bank would use
  the FBIL reference rate, so small differences are expected.
- **No holiday calendar:** coupon dates are not moved for weekends or
  holidays. There is no T+1 settlement.
- **Leap years:** corporate coupons are a fixed amount each year, with no
  adjustment for 366-day years.
- **Accounting categories:** follow RBI's investment portfolio directions
  (HTM, AFS and FVTPL, with HFT a sub-category of FVTPL). The book uses `AFS`
  and `FVTPL_HFT`; HTM is out of scope.
- **Simple products only:** fixed-coupon bonds, T-bills, FX spot and cash
  equities. No swaps, forwards or options yet.
- **No risk measures yet:** R0 measures value only. Sensitivities, limits and
  VaR start in R1–R2.

## Data

Synthetic or public data only.

- **Synthetic:** generated in code, with fixed random seeds where results need
  to be reproducible.
- **Public:** openly published datasets, with the source named in the script
  and the module README. Small trimmed snapshots that modules need to run
  offline are committed under `data/public/`, with source, download date and
  checksum in `data/public/SOURCE.md` (e.g. the Federal Reserve H.10 FX rates
  used by R0). Larger raw files are not committed; scripts take the path as
  an argument (e.g. `sandbox/fx_var_demo.py`).
- **Positions and portfolios** are always made up, never real.

No private or proprietary data is used or stored. `data/private/` and `.env`
are git-ignored as a safeguard.

## Limitations

- Results come from synthetic data and simplified models; they illustrate
  methods and are not calibrated to real markets.
- Not investment advice and not production risk software.
- Model assumptions (e.g. distribution shapes, stationarity) are stated per
  module and may not hold in practice.

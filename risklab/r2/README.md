# R2: Value at Risk, Expected Shortfall and Stressed VaR

Ticket: [tickets/R2.md](../../tickets/R2.md)

## Purpose

R1 says how much each desk gains or loses per 1 bp or per 1%, but those numbers
can't be compared or added across desks, because a 1% move isn't equally likely
in every market. R2 gives one ₹ loss number per desk and for the whole Treasury:

- **VaR 99% (1-day):** on 250 replayed days, the 3rd worst loss. It drives the limits.
- **ES 97.5%:** the average loss on the 6 worst days, so it sees how bad the tail is.
- **SVaR:** the same VaR on a made-up stress year.

It then checks VaR against limits that were set from the board's appetite
before the first run, and logs every amber and red.

## How to run

From the repo root, with requirements installed:

```bash
python -m risklab r2
```

```bash
python -m pytest
```

The history files are committed. This rewrites them, byte for byte the same
unless `config/var.yaml` or the seed changed:

```bash
python -m risklab.r2.generate
```

## Inputs

| File | What it is | Source |
|---|---|---|
| R0 inputs | Book, instruments, market data, H.10 FX snapshot, `config/run.yaml` (see [R0 README](../r0/README.md)) | SYNTHETIC / Fed H.10 |
| `config/var.yaml` | The 20 risk factors (shock type, daily volatility, `lh_days`), correlations and generator settings | SYNTHETIC |
| `data/synthetic/rf_history_normal.csv` | Daily factor changes for the 250 business days ending 2026-11-23 | SYNTHETIC |
| `data/synthetic/rf_history_stress.csv` | 250 stress scenarios, STRESS-001 to STRESS-250; not a real period | SYNTHETIC |
| `config/risk_appetite.yaml` | Assumed Tier 1 capital (₹16,000 cr), the 0.25% VaR rule and the 150% cap | SYNTHETIC |
| `config/limits.yaml` | The five VaR limits (L1-VAR and four L2-VAR rows), next to R1's 23 | SYNTHETIC (set by the PO) |

The run stops before printing anything, and names the problem, if:

- a history file doesn't have exactly 250 rows and the 20 factors, or has a gap
- a position has no risk factor
- a VaR limit row is missing, or the firm limit doesn't equal 0.25% of Tier 1 capital
- the desk VaR limits add up to more than 150% of the firm limit

The generator stops if a correlation matrix isn't positive definite, meaning no
set of markets could have all those correlations at once.

## Outputs

1. **The report (printed):** fingerprint, history hashes and conventions, then
   eight sections: VaR and ES, diversification, HS vs parametric, SVaR, 10-day
   estimates, the 3 worst Treasury days, full revaluation vs PV01, and VaR limits.
2. **`output/breach_log.csv`:** one row per amber or red VaR limit, with the same
   columns and action text as R1. R1 and R2 share the file. A rerun of either one
   replaces only its own rows for that date.

## Conventions

These are also printed in the report header.

- **Official method:** historical simulation (HS) with full revaluation. Each
  day's market moves are applied to today's market, every position is repriced
  with the R0 pricer on the as-of date (no carry or roll-down), and today's
  value is subtracted. P&L is in ₹ crore; a loss is negative.
- **Window:** 250 business days (Mon–Fri) ending on the as-of date.
- **Ranked-day rule:** VaR is the ⌈250 × (1 − c)⌉-th worst day: 95% → 13th,
  97.5% → 7th, 99% → 3rd. Tied days count as separate days.
- **Reporting:** VaR, ES and SVaR print as positive ₹ crore, labelled "loss".
  1-day is the official horizon. 10-day figures are 1-day × √10, labelled as
  estimates.
- **Mapping:**
  - A G-sec or T-bill yield moves by the curve change at its maturity (days ÷
    365), interpolated between the two neighbouring vertices. Before 3M it uses
    3M; after 30Y it uses 30Y.
  - A corporate bond adds its rating's spread change.
  - FX and shares move by their own % change.
- **Diversification:** Treasury VaR and ES come from the Treasury's summed P&L
  each day, never from adding the desk figures.
- **History:** Student-t moves, with one shared draw per day so that big days
  hit every market together. Each factor's sample volatility over the 250 days
  equals the stated one exactly (× 3 in the stress year). The two files use
  separate random streams under the same seed.
- **Parametric cross-check:** z × portfolio volatility, from R1's sensitivities
  and the normal window's covariances. Each bond's whole PV01 sits at its
  maturity, as in HS. This is not R1's cash-flow mapping, so the gap between
  the two methods shows the tails and not a mapping difference.
- **Limits:** usage = unrounded VaR ÷ limit. Green below 85%, amber 85% to
  100%, red above 100%. Limits are never resized because of a result.

## Stress window rule

Written now, applied in R4 once real history exists:

"The 12-month window since 2007 with the highest 1-day 99% VaR on
today's whole book, testing every rolling window. Market risk proposes it,
the CRO's risk committee approves it, and it is reviewed quarterly and
whenever the book's mix changes materially."

## Sample report

From `python -m risklab r2` (`...` marks a cut: the conventions and the factor table).

```
R2 - VaR, Expected Shortfall and Stressed VaR (SYNTHETIC book, Synthetic Bank Ltd Treasury)
As-of date   : 2026-11-23
Seed         : 2026
FX snapshot  : data/public/h10_fx_2026-11-23.csv (Fed H.10, sha256 f546721d1f1d)
Code         : git a11d8d83db9e-dirty
Python       : 3.15.2   numpy 2.5.5   pandas 3.1.2   scipy 1.18.1

Synthetic market history (settings in config/var.yaml)
  Normal : data/synthetic/rf_history_normal.csv
           sha256 09742c7e792ad7a1016cb9ce4251b655f1571da5e9cc3bb5a09898b575a5aa5c
           250 days, Student-t, 5 degrees of freedom, volatility x 1, random stream 1
  Stress : data/synthetic/rf_history_stress.csv
           sha256 55ace01907bc3b48bf96cc46449880df6ed85661eb6566140705927961c3d6c5
           250 days, Student-t, 4 degrees of freedom, volatility x 3, random stream 2,
                 correlations 50% of the way to 1 inside an asset class, x 1.5 across (cap +/-0.95)
...

----------------------------------------------------------------------------------------------------
1. 1-day VaR and ES, historical simulation with full revaluation (loss, INR crore)
----------------------------------------------------------------------------------------------------
Desk         VaR 95%  VaR 97.5%   VaR 99%   ES 97.5%
Rates           9.75      11.92     14.38      15.28
Credit          3.34       4.23      6.09       5.44
FX             10.13      14.54     15.75      15.80
Equity          5.23       6.01     10.50       9.28
Treasury       14.40      16.27     23.53      22.73
VaR = the 13th, 7th and 3rd worst of 250 days. ES = the average of the 6 worst.
The Treasury line uses the Treasury's own summed P&L each day, not the sum of the desk figures.

----------------------------------------------------------------------------------------------------
2. Diversification (loss, INR crore)
----------------------------------------------------------------------------------------------------
Measure     Sum of 4 desks   Treasury   Benefit  Benefit %
VaR 99%              46.72      23.53     23.19      49.6%
ES 97.5%             45.80      22.73     23.07      50.4%

----------------------------------------------------------------------------------------------------
3. Cross-check: historical simulation (HS, official) vs parametric VaR (loss, INR crore)
----------------------------------------------------------------------------------------------------
               ---------- 95% ----------     ---------- 99% ----------
Desk              HS  Parametric     Gap        HS  Parametric     Gap
Rates           9.75       10.08   -3.3%     14.38       14.25   +0.9%
Credit          3.34        3.97  -15.7%      6.09        5.61   +8.5%
FX             10.13        9.52   +6.4%     15.75       13.46  +17.0%
Equity          5.23        6.99  -25.2%     10.50        9.88   +6.2%
Treasury       14.40       16.35  -11.9%     23.53       23.12   +1.8%
Gap = HS / parametric - 1. Parametric = z x volatility (z 1.6449 at 95%, 2.3263 at 99%) from R1
sensitivities and the normal window's covariances. It assumes a bell curve and straight-line P&L.

----------------------------------------------------------------------------------------------------
4. Stressed VaR: today's positions on the SYNTHETIC stress year (loss, INR crore)
----------------------------------------------------------------------------------------------------
Desk         VaR 99%   SVaR 99%  SVaR / VaR
Rates          14.38      58.66       4.08x
Credit          6.09      20.99       3.45x
FX             15.75      41.24       2.62x
Equity         10.50      31.59       3.01x
Treasury       23.53      99.52       4.23x

----------------------------------------------------------------------------------------------------
5. 10-day figures (loss, INR crore)
----------------------------------------------------------------------------------------------------
VaR column : 10-day VaR 99%: estimate (√10 scaling)
SVaR column: 10-day SVaR 99%: estimate (√10 scaling)
Desk        10d VaR est.  10d SVaR est.
Rates              45.47         185.51
Credit             19.26          66.38
FX                 49.81         130.42
Equity             33.21          99.90
Treasury           74.42         314.72

----------------------------------------------------------------------------------------------------
6. Treasury tail days: the 3 worst days of the normal window (P&L, INR crore; a loss is negative)
----------------------------------------------------------------------------------------------------
Date          Treasury     Rates    Credit        FX    Equity
2026-08-26      -28.05     -9.71     -4.79     -9.97     -3.57
2026-09-16      -24.74     -3.30     -1.02    -15.75     -4.67
2026-06-24      -23.53     -7.49     -1.42    -14.80      0.18
The 3rd worst day is the Treasury's 99% VaR.

----------------------------------------------------------------------------------------------------
7. Full revaluation vs the PV01 shortcut (Rates desk, normal window)
----------------------------------------------------------------------------------------------------
Biggest gap: 2026-07-01. Full revaluation P&L INR 25.3019 cr, PV01 x move INR 25.0786 cr.
Gap INR 0.2233 cr = 0.88% of that day's P&L (bond prices bend: convexity).

----------------------------------------------------------------------------------------------------
8. VaR limits (RAG)   1 red, 1 amber, 3 green   (green < 85%, amber 85-100%, red > 100%)
----------------------------------------------------------------------------------------------------
Id             Scope             Measure         Unit           Today   Limit   Use %  Status
L2-VAR-FX      FX desk           1-day 99% VaR   INR crore      15.75   15.00   105.0  RED
L2-VAR-EQ      Equity desk       1-day 99% VaR   INR crore      10.50   12.00    87.5  AMBER
L1-VAR         Firm (Treasury)   1-day 99% VaR   INR crore      23.53   40.00    58.8  GREEN
L2-VAR-RATES   Rates desk        1-day 99% VaR   INR crore      14.38   24.00    59.9  GREEN
L2-VAR-CREDIT  Credit desk       1-day 99% VaR   INR crore       6.09    9.00    67.7  GREEN
Limits were set from appetite and business plan before the first run. A breach is reported, not resized.

Breach log: 2 row(s) for this date written to output/breach_log.csv (replaces only R2's rows; R1's stay).
```

## Limitations

- R2's VaR replays 250 synthetic days: it can't see a crisis outside the
  window, it jumps when big days enter or leave (cliff effect), and the 99%
  figure rests on one day, the 3rd worst. ES rests on only 6 days.
- The parametric cross-check assumes a bell curve and straight-line P&L, so
  it understates fat tails and ignores convexity.
- All volatilities, correlations and the stress year are assumptions, not
  market data.
- The stress year strengthens hedges as well as risks: every correlation
  between asset classes is multiplied by 1.5, including those that make FX
  offset the other desks. So SVaR (₹99.52 cr) is probably too low. To be fixed
  in R4.
- Each day is drawn on its own, so the history has no trends (like a rupee
  walking 0.4% a day), no volatility clustering (big days following big days)
  and no liquidity gaps. It obeys the √10 rule by construction, so it can't
  test it; R4's real history can.
- How long a position takes to exit isn't in 1-day VaR. `lh_days` carries it
  to R6.
- Spreads move by rating, not by issuer, so Infra Corp F's single-name risk
  isn't in VaR.
- 10-day figures are √10 estimates; real crisis moves cluster and trend, so
  they understate.
- Repricing on the as-of date ignores carry and roll-down.

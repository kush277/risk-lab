# R0: Synthetic trading book and market value by desk

Ticket: [tickets/R0.md](../../tickets/R0.md)

## Purpose

One labelled, synthetic trading book for a made-up Indian bank
("Synthetic Bank Ltd"), with a loader that checks it and a report that prints
market value (MV) by desk. Every later module (R1 sensitivities, R2 VaR,
stress, capital) runs on this same book.

## How to run

From the repo root, with requirements installed:

```bash
python -m risklab r0
```

```bash
python -m pytest
```

To rebuild the synthetic files (only needed if the design in `generate.py`
changes; same seed gives byte-identical files):

```bash
python -m risklab.r0.generate
```

## Inputs

| File | What it is | Source |
|---|---|---|
| `config/run.yaml` | As-of date, seed, FX snapshot file and its checksum | — |
| `config/hierarchy.yaml` | Bank > Treasury > desk > book, with each book's accounting category | SYNTHETIC |
| `config/risk_appetite.yaml` | Appetite statement and Tier 1-3 limits with owners (Tier 2-3 values set in R1's `config/limits.yaml`; Tier 1 TBD) | SYNTHETIC |
| `data/positions.csv` | 25 trades across Rates, Credit, FX, Equity | SYNTHETIC |
| `data/synthetic/instruments.csv` | Coupon, maturity, frequency, day count, rating per security | SYNTHETIC |
| `data/synthetic/market_data.csv` | Bond yields and equity prices for the as-of date | SYNTHETIC |
| `data/public/h10_fx_2026-11-23.csv` | USD and EUR rates, 2021 to 2026-11-23 | Fed H.10 (see `data/public/SOURCE.md`) |

### positions.csv columns

`trade_id, desk, book, instrument_type, instrument_id, currency, notional,
quantity, accounting_category, trade_date, source`

- `notional` is face value (bonds) or currency amount (FX), in full units of
  `currency` (not crore). `quantity` is a share count (equity). Exactly one is
  filled.
- Longs are positive, shorts negative.
- `instrument_type` is one of `GSEC`, `TBILL`, `CORP_BOND`, `FX_SPOT`, `EQUITY`.

## Output

A header with the as-of date, seed, FX snapshot file and checksum, and the
FX rates used, then MV in INR crore per desk and in total.

## How each MV is worked out

| Type | MV in INR |
|---|---|
| G-sec, corporate bond | full (dirty) price / 100 × face |
| T-bill | price / 100 × face |
| FX spot | currency amount × INR spot (the INR value of the open position) |
| Equity | quantity × price |

Bond prices are always computed from coupon, maturity and yield, never stored,
so R1 can bump the yield and reprice.

**Bond price from yield.** Every remaining cash flow (coupon, plus 100 at
maturity) is discounted at `(1 + y/f) ^ (f × t)`, where `f` is coupons per
year and `t` is years from the as-of date to the cash flow under the bond's
day count. Add them up: that is the full price. Accrued interest =
coupon rate × year fraction since the last coupon. Clean = full − accrued.

**T-bill:** `price = 100 / (1 + y × days / 365)` (the RBI T-bill formula).

## Assumptions

**Conventions**
- G-secs pay semi-annually, 30E/360. Corporates pay annually, ACT/365 (a
  fixed coupon each year; in leap years the 366-day period is not adjusted).
- Settlement is the as-of date itself (no T+1).
- No holiday calendar; coupon dates are not moved for weekends or holidays.
  All coupon days are on or before the 28th, so month arithmetic is exact.

**FX**
- FX spot is the Fed H.10 New York noon rate, not the FBIL reference rate an
  Indian bank would use. Expect small basis differences.
- The H.10 mirror quotes both series per 1 USD, so
  USD/INR = INR per USD and EUR/INR = INR per USD ÷ EUR per USD.
- FX positions are long USD 150m (two trades) and long EUR 40m.

**Synthetic market data (seed 2026)**
- G-sec and T-bill yields sit on a Nelson-Siegel curve
  (β0 = 7.20, β1 = −1.00, β2 = 0.20, τ = 2) — about 6.4% at 1y and
  7.1% at 30y — plus seeded noise with a 3 bp standard deviation.
- Corporate yield = curve yield at the same maturity + credit spread
  (AAA: 60–90 bp, AA: 130–180 bp, drawn by the seed) + 3 bp noise.
- Equity prices are drawn between ₹200 and ₹3,000 and rounded to ₹0.05.
- Synthetic market data exists only for 2026-11-23; any other date stops with
  "no market data".

**The book**
- Security names (`GS_2033_718`, `CB_NBFC_2030_825`, `EQ_BANK_01`, ...) are
  made up; terms are realistic but no real holding is implied.
- Sizes are drawn by the seed around the sizing guide: Rates long face
  ₹4,005 cr plus a ₹140 cr short in GS_2033 (FVTPL_HFT), Credit ₹1,500 cr face,
  Equity about ₹400 cr of value in lots of 100 shares.
- Each book holds one accounting category; the loader checks it. Categories
  follow RBI's investment portfolio directions: HTM, AFS and FVTPL, with Held
  for Trading (HFT) a sub-category of FVTPL. This book uses `AFS` and
  `FVTPL_HFT`; HTM (banking book) is out of scope. Changed from HFT/AFS in R0.1.

## Checks the loader makes

The loader checks every row and stops with one message listing each problem
by line number and trade_id, for example:

```
ERROR: Book failed checks; nothing was valued.
  positions.csv line 6 (trade_id T0005): desk is missing
  positions.csv line 15 (trade_id T0014): unknown instrument 'CB_NOPE_2030' (not in instruments.csv)
```

It checks: missing or unknown desk, book not in the hierarchy or on the wrong
desk, accounting category not matching the book, duplicate trade_id,
notional/quantity rules, unknown instrument or type mismatch, currency
mismatch, missing yield/price/FX for the as-of date, source not SYNTHETIC, and
that the FX snapshot's checksum matches `config/run.yaml`.

## Hand-priced bond (test tie-out)

Trade T0001: GS_2028_675, 6.75% G-sec maturing 15-Jun-2028, face ₹570 cr,
yield 6.5293%, as-of 23-Nov-2026.

- Last coupon 15-Jun-2026, next 15-Dec-2026. 30E/360 days from 23-Nov to
  15-Dec = 22, so the first cash flow is 22/180 = 0.1222 periods away.
- Coupon per period = 6.75 / 2 = 3.375. Discount per period = 1 + 0.065293/2
  = 1.0326465.

| Date | Cash flow | Periods | Discount factor | PV |
|---|---|---|---|---|
| 15-Dec-2026 | 3.375 | 0.122222 | 0.996081 | 3.361774 |
| 15-Jun-2027 | 3.375 | 1.122222 | 0.964591 | 3.255494 |
| 15-Dec-2027 | 3.375 | 2.122222 | 0.934096 | 3.152573 |
| 15-Jun-2028 | 103.375 | 3.122222 | 0.904565 | 93.509403 |
| **Full price** | | | | **103.279245** |

- Accrued = 6.75 × 158/360 = 2.9625 (15-Jun to 23-Nov is 158 days on
  30E/360). Clean price = 100.316745.
- MV = 103.279245 / 100 × 570 = **₹588.69 cr**. The code gives 588.6917; the
  test requires agreement within ₹0.01 cr.

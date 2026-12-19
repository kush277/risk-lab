# Dashboard export (R2.1)

Ticket: [tickets/R2.1.md](../../tickets/R2.1.md)

## What it does

Turns the latest R1 and R2 results into the six data files that the Treasury
market risk dashboard reads. It changes no calculation: it calls R1's and
R2's own functions and writes what they return.

The dashboard is a management and model-review view of the synthetic book:
firm VaR, ES and SVaR, every limit with its RAG status, the red and amber
limits that need a decision, how much each desk adds to firm VaR, the P&L
distribution behind the VaR, the historical simulation vs parametric
cross-check, and downloadable reports (limit report, breach log, model review
pack, scenario P&L vectors, regulatory summary extract).

## How to run

```bash
python -m risklab dashboard                  # writes output/dashboard/*.json
python -m risklab dashboard --out <folder>   # or anywhere else
```

The command prints the headline numbers and each file with its row count and
sha256. To refresh the dashboard, replace each file in its Sources panel.

It never writes the breach log (run `r1` and `r2` for that). If the code has
uncommitted changes, it still exports but warns that the files can't be tied
to a commit.

## Outputs (INR crore unless stated)

Each file is `{"rows": [...], "meta": [...]}`. `meta` holds this module's
source code, the run (commit, as-of date, seed) and what the file contains.
There are no timestamps, so the same commit, seed and data give byte-identical
files.

| File | One row per | What it holds |
|---|---|---|
| `limits.json` | limit (28) | today's value, limit, usage, RAG status, headroom, owner, approver, action |
| `desk_risk.json` | desk and Treasury | VaR 95 / 97.5 / 99%, ES 97.5%, SVaR 99%, parametric cross-check, 10-day estimates, incremental VaR, VaR limit usage |
| `diversification.json` | VaR 99%, ES 97.5% | sum of desks vs Treasury, and the benefit |
| `scenario_pnl.json` | scenario day (250 normal + 250 stress) | P&L of today's book by desk and for the Treasury, 4 decimals |
| `tail_days.json` | one of the Treasury's 3 worst days | P&L by desk on that day |
| `run_info.json` | fingerprint item or convention | commit, seed, as-of date, data hashes, method rules |

**Incremental VaR** is how much the firm's 1-day 99% VaR would fall if a
desk left the book: Treasury VaR minus the VaR of (Treasury P&L − desk P&L).
On 23 Nov 2026 the FX desk is over its own VaR limit (₹15.75 cr vs ₹15 cr)
but adds only ₹2.01 cr to firm VaR, because its P&L tends to offset the other
desks. The four desk figures don't add up to firm VaR.

## Checks

`tests/test_dashboard.py` checks the file contract, that every figure equals
R1's and R2's, that VaR, ES and SVaR can be recomputed from the scenario P&L
file alone, that two exports are byte-identical, and that the breach log is
untouched.

## Limitations

- The dashboard shows a snapshot: it changes only when new files are uploaded.
- Everything the files hold is synthetic, like the rest of risk-lab.

"""Generate the synthetic book and synthetic market data from a fixed seed.

Run once (or whenever the design changes):
    python -m risklab.r0.generate            # writes into data/
    python -m risklab.r0.generate --out DIR  # writes somewhere else (used by tests)

The output CSVs are committed. `python -m risklab r0` only reads them, so its
result cannot drift. Running this again with the same seed and as-of date
rewrites byte-identical files (a test checks this).

What is fixed by design (not random): which securities exist, their coupons
and maturities, which book holds them, and the FX amounts from the sizing
guide. What comes from the seed: position sizes, trade dates, the small yield
wobble around the curve, credit spreads within each rating band, and equity
prices.
"""
from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from risklab import ROOT, load_run_config

CRORE = 10_000_000

# ---- instrument designs (synthetic names, realistic-looking terms) ----
# (instrument_id, type, issuer, rating, coupon_pct, maturity)
GSECS = [
    ("GS_2028_675", "GSEC", "Government of India (synthetic)", "SOV", 6.75, date(2028, 6, 15)),
    ("GS_2030_690", "GSEC", "Government of India (synthetic)", "SOV", 6.90, date(2030, 4, 15)),
    ("GS_2033_718", "GSEC", "Government of India (synthetic)", "SOV", 7.18, date(2033, 8, 14)),
    ("GS_2035_710", "GSEC", "Government of India (synthetic)", "SOV", 7.10, date(2035, 4, 8)),
    ("GS_2039_726", "GSEC", "Government of India (synthetic)", "SOV", 7.26, date(2039, 2, 6)),
    ("GS_2046_730", "GSEC", "Government of India (synthetic)", "SOV", 7.30, date(2046, 6, 19)),
    ("GS_2056_725", "GSEC", "Government of India (synthetic)", "SOV", 7.25, date(2056, 10, 6)),
]
TBILLS = [
    ("TB_91D_20270128", "TBILL", "Government of India (synthetic)", "SOV", 0.0, date(2027, 1, 28)),
    ("TB_364D_20270902", "TBILL", "Government of India (synthetic)", "SOV", 0.0, date(2027, 9, 2)),
]
CORPS = [
    ("CB_PSUFIN_2029_745", "CORP_BOND", "PSU Financier A (synthetic)", "AAA", 7.45, date(2029, 3, 20)),
    ("CB_PSUPWR_2031_738", "CORP_BOND", "PSU Power B (synthetic)", "AAA", 7.38, date(2031, 9, 15)),
    ("CB_CORP_2032_770", "CORP_BOND", "Industrial Corp C (synthetic)", "AAA", 7.70, date(2032, 1, 25)),
    ("CB_NBFC_2028_810", "CORP_BOND", "NBFC D (synthetic)", "AA", 8.10, date(2028, 12, 10)),
    ("CB_NBFC_2030_825", "CORP_BOND", "NBFC E (synthetic)", "AA", 8.25, date(2030, 7, 22)),
    ("CB_CORP_2036_790", "CORP_BOND", "Infra Corp F (synthetic)", "AA", 7.90, date(2036, 5, 12)),
]
EQUITIES = ["EQ_BANK_01", "EQ_IT_01", "EQ_FMCG_01", "EQ_AUTO_01", "EQ_PHARMA_01", "EQ_ENERGY_01"]
FX = ["USD", "EUR"]

# Book name suffix -> RBI accounting category (HFT is a sub-category of FVTPL).
CATEGORY_BY_SUFFIX = {"HFT": "FVTPL_HFT", "AFS": "AFS"}

# ---- synthetic G-sec curve (Nelson-Siegel), yields in percent ----
NS_BETA0, NS_BETA1, NS_BETA2, NS_TAU = 7.20, -1.00, 0.20, 2.0
YIELD_WOBBLE_BP = 3.0                       # std dev of per-bond noise around the curve
SPREAD_BP = {"AAA": (60, 90), "AA": (130, 180)}

# ---- sizing guide ----
RATES_LONG_FACE_CR = 4000                   # gross long face across Rates longs
RATES_SHORT_FACE_CR = (100, 200)            # one short G-sec position in the HFT book
CREDIT_FACE_CR = 1500
EQUITY_MV_CR = 400
FX_AMOUNTS = [("USD", 100_000_000), ("USD", 50_000_000), ("EUR", 40_000_000)]   # long USD 150m, long EUR 40m


def ns_yield(t_years: float) -> float:
    """Synthetic G-sec par-ish yield (percent) at maturity t from the Nelson-Siegel curve."""
    x = t_years / NS_TAU
    load1 = (1 - np.exp(-x)) / x
    return NS_BETA0 + NS_BETA1 * load1 + NS_BETA2 * (load1 - np.exp(-x))


def _years(d1: date, d2: date) -> float:
    return (d2 - d1).days / 365.0


def _split(rng: np.random.Generator, total_cr: float, n: int, step_cr: float = 5) -> list[float]:
    """Split a total into n random positive parts, each rounded to step_cr crore."""
    w = rng.dirichlet(np.full(n, 5.0))
    return [max(step_cr, round(total_cr * wi / step_cr) * step_cr) for wi in w]


def build(seed: int, as_of: date) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (positions, instruments, market_data) DataFrames."""
    rng = np.random.default_rng(seed)

    # ---------- instruments ----------
    inst_rows = []
    for iid, typ, issuer, rating, cpn, mat in GSECS + TBILLS + CORPS:
        freq = {"GSEC": 2, "CORP_BOND": 1, "TBILL": 0}[typ]
        dc = {"GSEC": "30E/360", "CORP_BOND": "ACT/365", "TBILL": "ACT/365"}[typ]
        inst_rows.append(dict(instrument_id=iid, instrument_type=typ, issuer=issuer, rating=rating,
                              currency="INR", coupon_pct=cpn, maturity_date=mat.isoformat(),
                              coupon_freq=freq, day_count=dc, source="SYNTHETIC"))
    for iid in EQUITIES:
        inst_rows.append(dict(instrument_id=iid, instrument_type="EQUITY", issuer=f"{iid} Ltd (synthetic)",
                              rating="", currency="INR", coupon_pct="", maturity_date="",
                              coupon_freq="", day_count="", source="SYNTHETIC"))
    for ccy in FX:
        inst_rows.append(dict(instrument_id=ccy, instrument_type="FX_SPOT", issuer="", rating="",
                              currency=ccy, coupon_pct="", maturity_date="", coupon_freq="",
                              day_count="", source="SYNTHETIC"))
    instruments = pd.DataFrame(inst_rows)

    # ---------- market data (yields and equity prices) ----------
    md_rows = []
    gsec_yield = {}
    for iid, _, _, _, _, mat in GSECS + TBILLS:
        y = ns_yield(_years(as_of, mat)) + rng.normal(0.0, YIELD_WOBBLE_BP) / 100.0
        gsec_yield[iid] = round(y, 4)
        md_rows.append((iid, "yield_pct", gsec_yield[iid]))
    for iid, _, _, rating, _, mat in CORPS:
        lo, hi = SPREAD_BP[rating]
        spread_bp = rng.uniform(lo, hi)
        wobble_bp = rng.normal(0.0, YIELD_WOBBLE_BP)
        y = ns_yield(_years(as_of, mat)) + (spread_bp + wobble_bp) / 100.0
        md_rows.append((iid, "yield_pct", round(y, 4)))
    eq_price = {}
    for iid in EQUITIES:
        eq_price[iid] = round(rng.uniform(200.0, 3000.0) * 20) / 20   # tick size 0.05
        md_rows.append((iid, "price", eq_price[iid]))
    market_data = pd.DataFrame(
        [dict(as_of_date=as_of.isoformat(), instrument_id=i, field=f, value=v, source="SYNTHETIC")
         for i, f, v in md_rows])

    # ---------- positions ----------
    pos = []

    def add(desk, book, typ, iid, ccy, notional=None, quantity=None):
        cat = CATEGORY_BY_SUFFIX[book.rsplit("_", 1)[1]]
        trade_date = as_of - timedelta(days=int(rng.integers(1, 180)))
        pos.append(dict(trade_id=f"T{len(pos) + 1:04d}", desk=desk, book=book, instrument_type=typ,
                        instrument_id=iid, currency=ccy,
                        notional="" if notional is None else int(notional),
                        quantity="" if quantity is None else int(quantity),
                        accounting_category=cat, trade_date=trade_date.isoformat(), source="SYNTHETIC"))

    # Rates: 7 G-sec longs + 2 T-bill longs share the 4,000 cr; one extra G-sec short.
    rates_books = ["RATES_GSEC_HFT", "RATES_GSEC_AFS", "RATES_GSEC_AFS", "RATES_GSEC_HFT",
                   "RATES_GSEC_AFS", "RATES_GSEC_AFS", "RATES_GSEC_HFT"]
    sizes = _split(rng, RATES_LONG_FACE_CR, len(GSECS) + len(TBILLS))
    for (iid, *_), book, face in zip(GSECS, rates_books, sizes[:len(GSECS)]):
        add("Rates", book, "GSEC", iid, "INR", notional=face * CRORE)
    for (iid, *_), face in zip(TBILLS, sizes[len(GSECS):]):
        add("Rates", "RATES_TBILL_HFT", "TBILL", iid, "INR", notional=face * CRORE)
    short_cr = round(rng.uniform(*RATES_SHORT_FACE_CR) / 5) * 5
    add("Rates", "RATES_GSEC_HFT", "GSEC", "GS_2033_718", "INR", notional=-short_cr * CRORE)

    # Credit: 6 corporate bonds, half HFT half AFS.
    credit_books = ["CREDIT_CORP_AFS", "CREDIT_CORP_AFS", "CREDIT_CORP_HFT",
                    "CREDIT_CORP_HFT", "CREDIT_CORP_AFS", "CREDIT_CORP_HFT"]
    for (iid, *_), book, face in zip(CORPS, credit_books, _split(rng, CREDIT_FACE_CR, len(CORPS))):
        add("Credit", book, "CORP_BOND", iid, "INR", notional=face * CRORE)

    # FX: fixed amounts from the sizing guide.
    for ccy, amount in FX_AMOUNTS:
        add("FX", "FX_SPOT_HFT", "FX_SPOT", ccy, ccy, notional=amount)

    # Equity: split ~400 cr of value, convert to whole lots of 100 shares.
    eq_books = ["EQ_CASH_HFT", "EQ_CASH_HFT", "EQ_CASH_AFS", "EQ_CASH_HFT", "EQ_CASH_AFS", "EQ_CASH_HFT"]
    for iid, book, mv_cr in zip(EQUITIES, eq_books, _split(rng, EQUITY_MV_CR, len(EQUITIES))):
        qty = round(mv_cr * CRORE / eq_price[iid] / 100) * 100
        add("Equity", book, "EQUITY", iid, "INR", quantity=qty)

    positions = pd.DataFrame(pos)
    return positions, instruments, market_data


def write(out_dir: Path, seed: int, as_of: date) -> list[Path]:
    """Write the three CSVs into out_dir (positions.csv at top, the rest in synthetic/)."""
    positions, instruments, market_data = build(seed, as_of)
    (out_dir / "synthetic").mkdir(parents=True, exist_ok=True)
    paths = [out_dir / "positions.csv",
             out_dir / "synthetic" / "instruments.csv",
             out_dir / "synthetic" / "market_data.csv"]
    for df, p in zip([positions, instruments, market_data], paths):
        df.to_csv(p, index=False, lineterminator="\n")
    return paths


def main(argv: list[str] | None = None) -> None:
    cfg = load_run_config()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "data", help="output folder (default: data/)")
    args = ap.parse_args(argv)
    for p in write(args.out, cfg["seed"], cfg["as_of_date"]):
        print(f"wrote {p}")


if __name__ == "__main__":
    main()

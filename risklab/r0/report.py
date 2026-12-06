"""Value every position and print market value by desk, in INR crore.

Market value (MV) rules, all in INR:
- G-sec and corporate bond: full (dirty) price / 100 * face.
- T-bill: price / 100 * face.
- FX spot: currency amount * INR spot (the INR value of the open position).
- Equity: quantity * price.
Shorts carry a negative notional or quantity, so their MV is negative.
"""
from __future__ import annotations

import sys
from datetime import date

import pandas as pd

from risklab.r0.loader import DESKS, Book, BookDataError, load_book
from risklab.r0.pricing import bond_price, tbill_price

CRORE = 10_000_000


def value_positions(book: Book) -> pd.DataFrame:
    """Return one row per trade with price details and MV in INR and INR crore."""
    rows = []
    for r in book.positions.itertuples():
        inst = book.instruments.loc[r.instrument_id]
        fx = book.fx_spot[r.currency]
        price_per_100 = accrued = clean = yld = unit_price = None
        if r.instrument_type in {"GSEC", "CORP_BOND"}:
            yld = book.market_data[(r.instrument_id, "yield_pct")]
            p = bond_price(float(inst.coupon_pct), date.fromisoformat(inst.maturity_date),
                           int(inst.coupon_freq), inst.day_count, yld, book.as_of)
            price_per_100, accrued, clean = p.full, p.accrued, p.clean
            mv_ccy = r.notional * p.full / 100.0
        elif r.instrument_type == "TBILL":
            yld = book.market_data[(r.instrument_id, "yield_pct")]
            price_per_100 = tbill_price(yld, date.fromisoformat(inst.maturity_date), book.as_of)
            mv_ccy = r.notional * price_per_100 / 100.0
        elif r.instrument_type == "FX_SPOT":
            mv_ccy = r.notional
        elif r.instrument_type == "EQUITY":
            unit_price = book.market_data[(r.instrument_id, "price")]
            mv_ccy = r.quantity * unit_price
        else:  # the loader already rejects this; kept so a new type cannot slip through silently
            raise BookDataError(f"trade_id {r.trade_id}: no pricer for {r.instrument_type}")
        mv_inr = mv_ccy * fx
        rows.append(dict(trade_id=r.trade_id, desk=r.desk, book=r.book, instrument_type=r.instrument_type,
                         instrument_id=r.instrument_id, currency=r.currency, notional=r.notional,
                         quantity=r.quantity, yield_pct=yld, full_price=price_per_100, accrued=accrued,
                         clean_price=clean, unit_price=unit_price, fx_to_inr=fx,
                         mv_inr=mv_inr, mv_cr=mv_inr / CRORE))
    return pd.DataFrame(rows)


def mv_by_desk(valued: pd.DataFrame) -> pd.DataFrame:
    """Positions count and MV (INR crore) per desk, in the fixed desk order."""
    g = valued.groupby("desk").agg(positions=("trade_id", "count"), mv_cr=("mv_cr", "sum"))
    return g.reindex(DESKS).fillna({"positions": 0, "mv_cr": 0.0}).astype({"positions": int})


def render(book: Book, by_desk: pd.DataFrame) -> str:
    total_cr = by_desk["mv_cr"].sum()
    lines = [
        "R0 - Market value by desk (SYNTHETIC book, Synthetic Bank Ltd Treasury)",
        f"As-of date   : {book.as_of.isoformat()}",
        f"Seed         : {book.seed}",
        f"FX snapshot  : {book.fx_snapshot} (Fed H.10, sha256 {book.fx_snapshot_sha256[:12]})",
        f"FX used      : USD/INR {book.fx_spot['USD']:.4f}   EUR/INR {book.fx_spot['EUR']:.4f}   (source FED_H10)",
        "Other prices : SYNTHETIC (data/synthetic/market_data.csv)",
        "",
        f"{'Desk':<10}{'Positions':>10}{'MV (INR cr)':>16}",
        "-" * 36,
    ]
    for desk, r in by_desk.iterrows():
        lines.append(f"{desk:<10}{int(r.positions):>10d}{r.mv_cr:>16,.2f}")
    lines += ["-" * 36, f"{'Total':<10}{int(by_desk['positions'].sum()):>10d}{total_cr:>16,.2f}", "",
              "Bonds at full (dirty) price; FX = INR value of the currency amount; shorts are negative."]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    try:
        book = load_book()
    except BookDataError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    valued = value_positions(book)
    print(render(book, mv_by_desk(valued)))
    return 0

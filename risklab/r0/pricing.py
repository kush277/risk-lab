"""Pricing functions for the R0 book.

Bonds are always priced from coupon, maturity and yield, never from a stored
price, so later modules (R1) can bump the yield and reprice to get PV01.

Conventions (see risklab/r0/README.md for the reasoning):
- G-secs: semi-annual coupons, 30E/360 day count.
- Corporate bonds: annual coupons, ACT/365 day count.
- T-bills: price = 100 / (1 + y * days / 365)  (RBI T-bill formula).
- No holiday calendar: coupon dates are not moved for weekends or holidays.
- Settlement is the as-of date itself.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date


# ---------- day counts ----------

def days_30e_360(d1: date, d2: date) -> int:
    """30E/360: every month counts as 30 days, a 31st is treated as the 30th."""
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (min(d2.day, 30) - min(d1.day, 30))


def year_fraction(d1: date, d2: date, day_count: str) -> float:
    """Fraction of a year between two dates under the given day count."""
    if day_count == "30E/360":
        return days_30e_360(d1, d2) / 360.0
    if day_count == "ACT/365":
        return (d2 - d1).days / 365.0
    raise ValueError(f"Unknown day count {day_count!r}")


# ---------- coupon schedule ----------

def add_months(d: date, months: int) -> date:
    """Move a date by whole months. Only used with coupon days <= 28, so the
    day of month never needs adjusting."""
    if d.day > 28:
        raise ValueError(f"Coupon day {d} is after the 28th; not supported (keeps month arithmetic exact)")
    m = d.month - 1 + months
    return date(d.year + m // 12, m % 12 + 1, d.day)


def coupon_dates(maturity: date, freq: int, settle: date) -> tuple[date, list[date]]:
    """Return (previous coupon date, list of coupon dates after settle).

    Dates are built backwards from maturity in steps of 12/freq months."""
    step = 12 // freq
    future = []
    d = maturity
    while d > settle:
        future.append(d)
        d = add_months(d, -step)
    return d, sorted(future)


# ---------- prices ----------

@dataclass(frozen=True)
class BondPrice:
    full: float      # price per 100 face, including accrued interest ("dirty")
    accrued: float   # accrued interest per 100 face
    clean: float     # full - accrued


def bond_price(coupon_pct: float, maturity: date, freq: int, day_count: str,
               yield_pct: float, settle: date) -> BondPrice:
    """Price per 100 face from yield.

    Each remaining cash flow is discounted at (1 + y/f) ** (f * t), where t is
    the year fraction from settle to the cash flow date under the bond's day
    count. Between two coupon dates f * t is exactly the number of coupon
    periods (for 30E/360), which is the standard street convention.
    """
    if settle >= maturity:
        raise ValueError(f"Settle {settle} is on or after maturity {maturity}")
    y = yield_pct / 100.0
    prev, future = coupon_dates(maturity, freq, settle)
    coupon = coupon_pct / freq
    full = 0.0
    for d in future:
        cash = coupon + (100.0 if d == maturity else 0.0)
        t = year_fraction(settle, d, day_count)
        full += cash / (1.0 + y / freq) ** (freq * t)
    accrued = coupon_pct * year_fraction(prev, settle, day_count)
    return BondPrice(full=full, accrued=accrued, clean=full - accrued)


def tbill_price(yield_pct: float, maturity: date, settle: date) -> float:
    """T-bill price per 100 face: 100 / (1 + y * days / 365)."""
    days = (maturity - settle).days
    if days <= 0:
        raise ValueError(f"T-bill maturity {maturity} is not after settle {settle}")
    return 100.0 / (1.0 + yield_pct / 100.0 * days / 365.0)

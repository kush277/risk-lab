"""The R2 engine: reprice the whole book under every scenario day.

Plain words:
- Full revaluation: apply one day's market moves to today's market data,
  reprice every position with the R0 pricer on the as-of date, and subtract
  today's value. Do that for all 250 days. A loss is negative.
- The Treasury's P&L on a day is the sum of its desks' P&L on that same day,
  so gains on one desk offset losses on another.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from fractions import Fraction

import numpy as np
import pandas as pd
from scipy.stats import norm

from risklab.r0.loader import DESKS, Book
from risklab.r0.report import value_positions
from risklab.r1.measures import BOND_TYPES, CRORE, bond_pv01_by_vertex
from risklab.r2.history import factor_names, position_factors

TREASURY = "Treasury"
UNITS = DESKS + [TREASURY]      # every line the report prints, in order


# ---------------------------------------------------------------- full revaluation

def shocked_book(book: Book, moves: pd.Series, factors: dict[str, dict[str, float]]) -> Book:
    """Today's book with one day's market moves applied to yields, FX and share prices."""
    market, fx = dict(book.market_data), dict(book.fx_spot)
    for r in book.positions.itertuples():
        move = sum(w * moves[f] for f, w in factors[r.trade_id].items())
        if r.instrument_type in BOND_TYPES:                # bp -> yield percent
            key = (r.instrument_id, "yield_pct")
            market[key] = book.market_data[key] + move / 100.0
        elif r.instrument_type == "FX_SPOT":
            fx[r.currency] = book.fx_spot[r.currency] * (1.0 + move / 100.0)
        else:
            key = (r.instrument_id, "price")
            market[key] = book.market_data[key] * (1.0 + move / 100.0)
    return replace(book, market_data=market, fx_spot=fx)


def scenario_pnl(book: Book, history: pd.DataFrame) -> pd.DataFrame:
    """P&L in INR crore: one row per scenario day, one column per trade."""
    factors = position_factors(book)
    today = value_positions(book)["mv_inr"].to_numpy()
    rows = [(value_positions(shocked_book(book, moves, factors))["mv_inr"].to_numpy() - today) / CRORE
            for _, moves in history.iterrows()]
    return pd.DataFrame(rows, index=history.index, columns=list(book.positions["trade_id"]))


def by_book(book: Book, pnl: pd.DataFrame) -> pd.DataFrame:
    return pnl.T.groupby(book.positions.set_index("trade_id")["book"]).sum().T


def by_desk(book: Book, pnl: pd.DataFrame) -> pd.DataFrame:
    """Daily P&L per desk, plus the Treasury = the sum of all positions that day."""
    desks = pnl.T.groupby(book.positions.set_index("trade_id")["desk"]).sum().T.reindex(columns=DESKS, fill_value=0.0)
    desks[TREASURY] = pnl.sum(axis=1)
    return desks


# ---------------------------------------------------------------- straight-line (sensitivity) view

def position_exposures(book: Book) -> pd.DataFrame:
    """INR crore gained per +1 unit (1 bp or 1%) of each factor, one row per trade.

    Uses the R1 sensitivities with the same maturity mapping as the full
    revaluation: a bond's whole PV01 sits at its maturity, and a corporate
    bond's PV01 also sits on its rating's spread. PV01 is a gain when yields
    fall, so a rise of 1 bp is minus PV01."""
    factors = position_factors(book)
    pv01 = bond_pv01_by_vertex(book).groupby("trade_id")["pv01_inr"].sum()
    mv = value_positions(book).set_index("trade_id")["mv_inr"]
    out = pd.DataFrame(0.0, index=list(book.positions["trade_id"]), columns=factor_names())
    for tid, weights in factors.items():
        per_unit = -pv01[tid] if tid in pv01.index else mv[tid] * 0.01
        for f, w in weights.items():
            out.at[tid, f] = per_unit * w / CRORE
    return out


def desk_exposures(book: Book, exposures: pd.DataFrame) -> pd.DataFrame:
    """Exposures per desk and for the Treasury (one row each)."""
    out = exposures.groupby(book.positions.set_index("trade_id")["desk"]).sum().reindex(DESKS, fill_value=0.0)
    out.loc[TREASURY] = exposures.sum()
    return out


def pv01_shortcut_gap(book: Book, history: pd.DataFrame, pnl: pd.DataFrame, exposures: pd.DataFrame) -> dict:
    """The day on which the Rates desk's full revaluation differs most from PV01 x move."""
    full = by_desk(book, pnl)["Rates"]
    shortcut = history @ desk_exposures(book, exposures).loc["Rates"]
    gap = full - shortcut
    day = gap.abs().idxmax()
    return dict(day=day, full_cr=full[day], shortcut_cr=shortcut[day], gap_cr=gap[day],
                gap_pct=abs(gap[day] / full[day]) * 100.0)


# ---------------------------------------------------------------- VaR from the ranked days

def var_rank(n_days: int, confidence: float) -> int:
    """Which worst day is the VaR: the n x (1 - c)-th, rounded up. 99% of 250 days -> 3rd.
    Uses exact fractions, because floats turn 20000 x (1 - 0.95) into just over 1000."""
    return math.ceil(n_days * (1 - Fraction(str(confidence))))


def hs_var(pnl: pd.Series, confidence: float) -> float:
    """Historical-simulation VaR: the loss on the ranked day, as a positive number."""
    return float(-np.sort(pnl.to_numpy())[var_rank(len(pnl), confidence) - 1])


def hs_es(pnl: pd.Series, confidence: float = 0.975) -> float:
    """Expected Shortfall: the average loss on the days beyond the VaR day, as a
    positive number. 97.5% of 250 days -> the 6 worst."""
    n_tail = math.floor(len(pnl) * (1 - Fraction(str(confidence))))
    return math.fsum(-np.sort(pnl.to_numpy())[:n_tail]) / n_tail


def diversification(desks: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Sum of the desk figures vs the Treasury's own figure. The difference is the
    benefit of desks not losing on the same days."""
    out = {}
    for name, f in (("VaR 99%", lambda p: hs_var(p, 0.99)), ("ES 97.5%", hs_es)):
        total, treasury = sum(f(desks[d]) for d in DESKS), f(desks[TREASURY])
        out[name] = dict(sum_of_desks=total, treasury=treasury, benefit=total - treasury,
                         benefit_pct=(total - treasury) / total * 100.0 if total else 0.0)
    return out


# ---------------------------------------------------------------- parametric cross-check

def z_score(confidence: float) -> float:
    """How many standard deviations the bell curve needs: 1.6449 at 95%, 2.3263 at 99%."""
    return float(norm.ppf(confidence))


def parametric_var(exposures, cov, confidence: float | None = None, z: float | None = None) -> float:
    """z x portfolio volatility. Volatility comes from the exposures (INR crore per
    1 bp or 1%) and the factors' covariances: offsetting or weakly linked
    positions add up to less than the sum of their parts."""
    e, c = np.asarray(exposures, dtype=float), np.asarray(cov, dtype=float)
    return (z_score(confidence) if z is None else z) * math.sqrt(e @ c @ e)


# ---------------------------------------------------------------- the R2 result

@dataclass
class VarResult:
    pnl: pd.DataFrame              # normal window: day x trade, INR crore
    desks: pd.DataFrame            # normal window: day x desk, plus Treasury
    stress_desks: pd.DataFrame     # stress year: scenario x desk, plus Treasury
    exposures: pd.DataFrame        # sensitivities per desk, INR crore per 1 bp or 1%
    cov: pd.DataFrame              # factor covariances from the normal window
    var_99: dict[str, float]       # 1-day 99% VaR, official (drives the limits)
    svar_99: dict[str, float]      # the same on the stress year
    shortcut_gap: dict


def compute(book: Book, normal: pd.DataFrame, stress: pd.DataFrame) -> VarResult:
    """Everything the report needs. SVaR is the same engine and the same positions,
    fed the stress-year file instead of the normal one."""
    pnl, exposures = scenario_pnl(book, normal), position_exposures(book)
    desks, stress_desks = by_desk(book, pnl), by_desk(book, scenario_pnl(book, stress))
    return VarResult(pnl=pnl, desks=desks, stress_desks=stress_desks,
                     exposures=desk_exposures(book, exposures), cov=normal.cov(),
                     var_99={u: hs_var(p, 0.99) for u, p in desks.items()},
                     svar_99={u: hs_var(p, 0.99) for u, p in stress_desks.items()},
                     shortcut_gap=pv01_shortcut_gap(book, normal, pnl, exposures))


def ten_day(one_day: float) -> float:
    """1-day x square root of 10: right only if days are independent, so an estimate."""
    return one_day * math.sqrt(10)


def tail_days(desks: pd.DataFrame, n: int = 3) -> pd.DataFrame:
    """The Treasury's n worst days, worst first, with each desk's P&L on that day."""
    return desks.sort_values(TREASURY, kind="stable").head(n)

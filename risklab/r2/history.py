"""Load and check the risk-factor histories, and map each position to its factors.

The loader refuses to continue if a file has a gap: it lists every problem with
the file name and the line or factor, so a bad history never produces a VaR.
"""
from __future__ import annotations

import math
from datetime import date
from pathlib import Path

import pandas as pd

from risklab import ROOT, load_yaml
from risklab.r0.loader import Book
from risklab.r1.measures import BOND_TYPES, vertex_weights
from risklab.r2.generate import STRESS_HEADER

MAX_LISTED = 10      # problems shown before "... and n more"


class HistoryError(Exception):
    """Raised when a history file fails a check or a position has no risk factor."""


def factor_names() -> list[str]:
    return [f["name"] for f in load_yaml("config/var.yaml")["factors"]]


def load_history(kind: str, as_of: date, path: Path | None = None) -> pd.DataFrame:
    """Daily factor changes (bp or %), one row per day, indexed by date or STRESS-nnn."""
    cfg = load_yaml("config/var.yaml")
    path = path or ROOT / cfg["files"][kind]
    names, n = factor_names(), cfg["window_days"]
    if not path.exists():
        raise HistoryError(f"History file not found: {path}")

    errors, skip = [], 0
    if kind == "stress":
        skip = 1
        with open(path, encoding="utf-8") as f:
            if f.readline().rstrip("\n") != STRESS_HEADER:
                raise HistoryError(f"{path.name} line 1: must be {STRESS_HEADER!r}")
        label, expected = "scenario", [f"STRESS-{i:03d}" for i in range(1, n + 1)]
    else:
        label, expected = "date", [d.date().isoformat() for d in pd.bdate_range(end=as_of, periods=n)]

    raw = pd.read_csv(path, dtype=str, keep_default_na=False, skiprows=skip)
    if list(raw.columns) != [label] + names:
        missing = [c for c in [label] + names if c not in raw.columns]
        extra = [c for c in raw.columns if c not in [label] + names]
        raise HistoryError(f"{path.name}: expected column {label!r} and the {len(names)} factors in config/var.yaml "
                           f"order; missing {missing}, unexpected {extra}")

    if len(raw) != n:
        errors.append(f"{path.name}: has {len(raw)} rows, needs exactly {n}")
    first_line = skip + 2
    for i, (got, want) in enumerate(zip(raw[label], expected)):
        if got != want:      # later rows are all shifted, so only the first mismatch is useful
            errors.append(f"{path.name} line {i + first_line}: {label} is {got!r}, expected {want}")
            break
    for i, row in enumerate(raw.itertuples(index=False)):
        for name, cell in zip(names, row[1:]):
            try:
                ok = math.isfinite(float(cell))
            except ValueError:
                ok = False
            if not ok:
                errors.append(f"{path.name} line {i + first_line} ({row[0]}): {name} is {cell!r}, not a number")
    if errors:
        more = [f"... and {len(errors) - MAX_LISTED} more"] if len(errors) > MAX_LISTED else []
        raise HistoryError("Risk-factor history failed checks; no VaR was produced.\n  "
                           + "\n  ".join(errors[:MAX_LISTED] + more))
    return raw.set_index(label).astype(float)


def position_factors(book: Book, names: list[str] | None = None) -> dict[str, dict[str, float]]:
    """trade_id -> {factor: weight}: how much of each factor's move the position feels.

    - G-sec or T-bill: the curve move at its maturity (days / 365), interpolated
      between the two neighbouring vertices.
    - Corporate bond: the same, plus the whole move of its rating's spread.
    - FX and shares: their own % move."""
    names = set(factor_names() if names is None else names)
    out, errors = {}, []
    for r in book.positions.itertuples():
        inst = book.instruments.loc[r.instrument_id]
        if r.instrument_type in BOND_TYPES:
            years = (date.fromisoformat(inst.maturity_date) - book.as_of).days / 365.0
            w = {f"GSEC_{v}": x for v, x in vertex_weights(years).items()}
            if r.instrument_type == "CORP_BOND":
                w[f"SPREAD_{inst.rating}"] = 1.0
        elif r.instrument_type == "FX_SPOT":
            w = {f"FX_{r.currency}": 1.0}
        else:
            w = {r.instrument_id: 1.0}
        missing = sorted(set(w) - names)
        if missing:
            errors.append(f"trade_id {r.trade_id} ({r.instrument_id}): no risk factor {', '.join(missing)} "
                          f"in config/var.yaml")
        out[r.trade_id] = w
    if errors:
        raise HistoryError("Positions without a risk factor; no VaR was produced.\n  " + "\n  ".join(errors))
    return out

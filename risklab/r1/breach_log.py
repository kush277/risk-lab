"""Breach log: one row per amber or red limit per as-of date.

Rerunning the same as-of date replaces that date's rows, so the log never
holds duplicates and always reflects the latest run for each date. R1 and R2
share the file: each replaces only its own rows (VaR rows belong to R2).
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from risklab import ROOT
from risklab.r1.limits import ACTIONS, STATUS_ORDER, VAR_MEASURES, LimitResult

COLUMNS = ["as_of", "limit_id", "scope", "measure", "value", "limit", "usage_pct", "status", "owner",
           "action_required"]
DEFAULT_PATH = ROOT / "output" / "breach_log.csv"


def breach_rows(as_of: date, results: list[LimitResult]) -> pd.DataFrame:
    rows = [dict(as_of=as_of.isoformat(), limit_id=r.limit.id, scope=r.scope_text, measure=r.limit.measure,
                 value=round(r.value, 2), limit=r.limit.value, usage_pct=round(r.usage_pct, 1),
                 status=r.status, owner=r.limit.owner, action_required=ACTIONS[r.status])
            for r in results if r.status in ("amber", "red")]
    return pd.DataFrame(rows, columns=COLUMNS)


def write_breach_log(as_of: date, results: list[LimitResult], path: Path | None = None,
                     module: str = "r1") -> pd.DataFrame:
    """Replace this module's rows for this as-of date with today's ambers and reds.
    Returns the rows written for this date."""
    path = path or DEFAULT_PATH
    new = breach_rows(as_of, results)
    if path.exists():
        old = pd.read_csv(path, dtype={"as_of": str})
        mine = old["measure"].isin(VAR_MEASURES) == (module == "r2")
        old = old[~((old["as_of"] == as_of.isoformat()) & mine)]
        frames = [x for x in (old, new) if len(x)]
        log = pd.concat(frames, ignore_index=True) if frames else new
    else:
        log = new
    log = log.assign(_s=log["status"].map(STATUS_ORDER)).sort_values(["as_of", "_s", "limit_id"]).drop(columns="_s")
    path.parent.mkdir(parents=True, exist_ok=True)
    log.to_csv(path, index=False, columns=COLUMNS)
    return new

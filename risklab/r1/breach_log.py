"""Breach log: one row per amber or red limit per as-of date.

Rerunning the same as-of date replaces that date's rows, so the log never
holds duplicates and always reflects the latest run for each date.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from risklab import ROOT
from risklab.r1.limits import ACTIONS, STATUS_ORDER, LimitResult

COLUMNS = ["as_of", "limit_id", "scope", "measure", "value", "limit", "usage_pct", "status", "owner",
           "action_required"]
DEFAULT_PATH = ROOT / "output" / "breach_log.csv"


def breach_rows(as_of: date, results: list[LimitResult]) -> pd.DataFrame:
    rows = [dict(as_of=as_of.isoformat(), limit_id=r.limit.id, scope=r.scope_text, measure=r.limit.measure,
                 value=round(r.value, 2), limit=r.limit.value, usage_pct=round(r.usage_pct, 1),
                 status=r.status, owner=r.limit.owner, action_required=ACTIONS[r.status])
            for r in results if r.status in ("amber", "red")]
    return pd.DataFrame(rows, columns=COLUMNS)


def write_breach_log(as_of: date, results: list[LimitResult], path: Path | None = None) -> pd.DataFrame:
    """Replace this as-of date's rows in the log with today's ambers and reds.
    Returns the rows written for this date."""
    path = path or DEFAULT_PATH
    new = breach_rows(as_of, results)
    if path.exists():
        old = pd.read_csv(path, dtype={"as_of": str})
        old = old[old["as_of"] != as_of.isoformat()]
        log = pd.concat([old, new], ignore_index=True) if len(old) else new
    else:
        log = new
    log = log.assign(_s=log["status"].map(STATUS_ORDER)).sort_values(["as_of", "_s", "limit_id"]).drop(columns="_s")
    path.parent.mkdir(parents=True, exist_ok=True)
    log.to_csv(path, index=False, columns=COLUMNS)
    return new

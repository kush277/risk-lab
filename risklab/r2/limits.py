"""Score the VaR limits with R1's bands: green below 85%, amber 85-100%, red above 100%.

Usage = today's 1-day 99% VaR / limit, before any rounding.
"""
from __future__ import annotations

from risklab.r1.limits import STATUS_ORDER, Limit, LimitResult, status_for
from risklab.r2.engine import TREASURY


def evaluate_var(var_99: dict[str, float], limits: list[Limit]) -> list[LimitResult]:
    """Reds first, then ambers, then greens; within a colour, in limits.yaml order."""
    out = []
    for lim in limits:
        value = var_99[lim.scope.get("desk", TREASURY)]
        usage = max(value, 0.0) / lim.value * 100.0      # a negative VaR means no loss, so no usage
        out.append(LimitResult(lim, "", value, usage, status_for(usage)))
    return sorted(out, key=lambda r: STATUS_ORDER[r.status])


def firm_hit_without_desk(results: list[LimitResult]) -> bool:
    """True if the firm limit is amber or red while every desk VaR limit is green."""
    hit = [r.limit for r in results if r.status != "green"]
    return any("firm" in x.scope for x in hit) and not any("desk" in x.scope for x in hit)

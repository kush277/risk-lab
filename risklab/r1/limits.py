"""Load config/limits.yaml, check every row, and score each limit green/amber/red.

Plain words:
- Usage = |today's measure| / limit. The sign is dropped because a limit caps
  the size of the risk, long or short.
- Green below 85%, amber from 85% to 100%, red above 100%.
- An "each issuer" or "each stock" limit is checked against every issuer or
  stock on its own; the main table shows the worst one.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path

import yaml

from risklab import ROOT, load_yaml
from risklab.r0.loader import DESKS
from risklab.r1.measures import BUCKETS, LAKH, Measures

REQUIRED_FIELDS = ("id", "tier", "scope", "measure", "unit", "value", "owner", "approved_by")

# measure -> unit it must be stated in
MEASURE_UNITS = {
    "pv01": "INR lakh per bp",
    "cs01": "INR lakh per bp",
    "net_open_position": "USD million",
    "gross_position": "INR crore",
    "issuer_exposure": "INR crore",
    "fx_delta": "INR crore per 1%",
    "equity_delta": "INR crore per 1%",
    "market_value": "INR crore",
    "var_99_1d": "INR crore",
}
VAR_MEASURES = {"var_99_1d"}      # scored and logged by R2; every other measure belongs to R1
MEASURE_LABELS = {
    "pv01": "PV01", "cs01": "CS01", "net_open_position": "Net open position",
    "gross_position": "Gross position", "issuer_exposure": "Issuer exposure (MV)",
    "fx_delta": "FX delta", "equity_delta": "Equity delta", "market_value": "Market value",
    "var_99_1d": "1-day 99% VaR",
}
# measure -> the scope shapes it can be measured on (sets of scope keys)
ALLOWED_SCOPES = {
    "pv01": [{"desk"}, {"desk", "bucket"}, {"book"}],
    "cs01": [{"desk"}, {"desk", "bucket"}, {"book"}, {"desk", "rating"}, {"desk", "each"}],
    "net_open_position": [{"desk"}],
    "gross_position": [{"desk"}, {"book"}],
    "issuer_exposure": [{"desk", "each"}, {"desk", "each", "rating"}],
    "fx_delta": [{"currency"}],
    "equity_delta": [{"desk"}, {"book"}],
    "market_value": [{"desk", "each"}],
    "var_99_1d": [{"firm"}, {"desk"}],
}
EACH_FOR_MEASURE = {"cs01": "issuer", "issuer_exposure": "issuer", "market_value": "stock"}

AMBER_FROM_PCT = 85.0
RED_ABOVE_PCT = 100.0
STATUS_ORDER = {"red": 0, "amber": 1, "green": 2}
ACTIONS = {
    "red": "red: reduce or request a temporary increase from the level above the limit owner by end of next day",
    "amber": "amber: monitor",
}


class LimitsConfigError(Exception):
    """Raised when config/limits.yaml has a bad row. Stops the run."""


@dataclass(frozen=True)
class Limit:
    id: str
    tier: int
    scope: dict
    measure: str
    unit: str
    value: float
    owner: str
    approved_by: str


def _books(hierarchy: dict) -> set[str]:
    return {b for d in hierarchy["bank"]["treasury"]["desks"].values() for b in d["books"]}


def _check_row(i: int, row, books: set[str], seen: set[str]) -> list[str]:
    name = f"config/limits.yaml row {i}" + (f" ({row.get('id')})" if isinstance(row, dict) and row.get("id") else "")
    if not isinstance(row, dict):
        return [f"{name}: is not a mapping of fields"]
    errs = []
    missing = [f for f in REQUIRED_FIELDS if row.get(f) in (None, "")]
    if missing:
        errs.append(f"{name}: missing field(s) {', '.join(missing)}")
    unknown = sorted(set(row) - set(REQUIRED_FIELDS))
    if unknown:
        errs.append(f"{name}: unknown field(s) {', '.join(unknown)}")
    if row.get("id") in seen:
        errs.append(f"{name}: duplicate id")
    seen.add(row.get("id"))

    tier = row.get("tier")
    if tier is not None and (isinstance(tier, bool) or tier not in (1, 2, 3)):
        errs.append(f"{name}: tier must be 1, 2 or 3, got {tier!r}")

    value = row.get("value")
    if value is not None and value != "":
        if isinstance(value, bool) or not isinstance(value, Real):
            errs.append(f"{name}: value must be a number, got {value!r}")
        elif value <= 0:
            errs.append(f"{name}: value must be above zero, got {value}")

    measure = row.get("measure")
    if measure and measure not in MEASURE_UNITS:
        errs.append(f"{name}: unknown measure {measure!r} (expected one of {sorted(MEASURE_UNITS)})")
        return errs
    if measure and row.get("unit") and row["unit"] != MEASURE_UNITS[measure]:
        errs.append(f"{name}: unit {row['unit']!r} does not match measure {measure} ({MEASURE_UNITS[measure]!r})")

    scope = row.get("scope")
    if scope in (None, ""):
        return errs
    if not isinstance(scope, dict):
        errs.append(f"{name}: scope must be a mapping such as {{desk: Rates}}, got {scope!r}")
        return errs
    if measure and set(scope) not in ALLOWED_SCOPES[measure]:
        shapes = " or ".join("{" + ", ".join(sorted(s)) + "}" for s in ALLOWED_SCOPES[measure])
        errs.append(f"{name}: scope keys {sorted(scope)} not allowed for {measure} (use {shapes})")
    if "firm" in scope and scope["firm"] != "Treasury":
        errs.append(f"{name}: firm scope must be {{firm: Treasury}}, got {scope['firm']!r}")
    if "desk" in scope and scope["desk"] not in DESKS:
        errs.append(f"{name}: unknown desk {scope['desk']!r}")
    if "book" in scope and scope["book"] not in books:
        errs.append(f"{name}: book {scope['book']!r} is not in config/hierarchy.yaml")
    if "bucket" in scope and scope["bucket"] not in BUCKETS:
        errs.append(f"{name}: unknown bucket {scope['bucket']!r} (expected one of {BUCKETS})")
    if "each" in scope and measure in EACH_FOR_MEASURE and scope["each"] != EACH_FOR_MEASURE[measure]:
        errs.append(f"{name}: each: {scope['each']!r} does not fit {measure} (use each: {EACH_FOR_MEASURE[measure]})")
    return errs


def _check_var_limits(limits: list[Limit]) -> list[str]:
    """VaR limits must be complete, follow the appetite statement, and the desk
    limits may add up to no more than 150% of the firm limit."""
    appetite = load_yaml("config/risk_appetite.yaml")
    rule, capital = appetite["var_appetite"], appetite["tier_1_capital"]["value"]
    var = [x for x in limits if x.measure == "var_99_1d"]
    firm, desks = [x for x in var if "firm" in x.scope], [x for x in var if "desk" in x.scope]
    errs = []
    if len(firm) != 1:
        errs.append(f"config/limits.yaml: expected one var_99_1d row for the firm (Treasury), found {len(firm)}")
    for desk in DESKS:
        n = sum(x.scope["desk"] == desk for x in desks)
        if n != 1:
            errs.append(f"config/limits.yaml: expected one var_99_1d row for desk {desk}, found {n}")
    if errs:
        return errs
    pct = rule["max_pct_of_tier_1"]
    from_appetite = pct / 100.0 * capital
    if abs(firm[0].value - from_appetite) > 1e-9:
        errs.append(f"config/limits.yaml {firm[0].id}: limit {firm[0].value:g} does not match the appetite rule, "
                    f"{pct}% of Tier 1 capital INR {capital:,} cr = {from_appetite:g}")
    total, cap_pct = sum(x.value for x in desks), rule["desk_limits_max_pct_of_firm"]
    cap = cap_pct / 100.0 * firm[0].value
    if total > cap + 1e-9:
        errs.append(f"config/limits.yaml {', '.join(x.id for x in desks)}: desk VaR limits add up to {total:g}, "
                    f"more than {cap_pct}% of {firm[0].id} ({cap:g})")
    return errs


def load_limits(path: Path | None = None) -> list[Limit]:
    """R1's sensitivity limits. The whole file is checked, VaR rows included."""
    return [x for x in load_all_limits(path) if x.measure not in VAR_MEASURES]


def load_var_limits(path: Path | None = None) -> list[Limit]:
    """R2's VaR limits. These must be complete and within the appetite."""
    limits = load_all_limits(path)
    errors = _check_var_limits(limits)
    if errors:
        raise LimitsConfigError("VaR limits failed checks; no limit report was produced.\n  " + "\n  ".join(errors))
    return [x for x in limits if x.measure in VAR_MEASURES]


def load_all_limits(path: Path | None = None) -> list[Limit]:
    """Read and check limits.yaml. Any bad row stops the run, naming the row."""
    path = path or ROOT / "config" / "limits.yaml"
    if not path.exists():
        raise LimitsConfigError(f"Limits file not found: {path}")
    with open(path, encoding="utf-8") as f:
        doc = yaml.safe_load(f) or {}
    rows = doc.get("limits")
    if not isinstance(rows, list) or not rows:
        raise LimitsConfigError(f"{path.name}: expected a non-empty 'limits:' list")
    books = _books(load_yaml("config/hierarchy.yaml"))
    errors, seen = [], set()
    for i, row in enumerate(rows, start=1):
        errors += _check_row(i, row, books, seen)
    if errors:
        raise LimitsConfigError("Limits failed checks; no limit report was produced.\n  " + "\n  ".join(errors))
    return [Limit(id=str(r["id"]), tier=int(r["tier"]), scope=dict(r["scope"]), measure=r["measure"],
                  unit=r["unit"], value=float(r["value"]), owner=r["owner"], approved_by=r["approved_by"])
            for r in rows]


# ---------------------------------------------------------------- measuring a limit's scope

def _short_issuer(name: str) -> str:
    return name.replace(" (synthetic)", "")


def scope_label(limit: Limit) -> str:
    s = limit.scope
    if "firm" in s:
        return f"Firm ({s['firm']})"
    if "each" in s:
        base = f"Each {s['each']}" if "rating" not in s else f"Each {s['rating']} {s['each']}"
        return base
    if "book" in s:
        return s["book"]
    if "currency" in s:
        return s["currency"]
    if "bucket" in s:
        return f"{s['desk']} {s['bucket']}"
    if "rating" in s:
        return f"{s['desk']}, {s['rating']}"
    return f"{s['desk']} desk"


def scope_values(m: Measures, limit: Limit) -> list[tuple[str, float]]:
    """Today's measure for the limit's scope, in the limit's unit.
    One (label, value) pair, or one per issuer/stock for 'each' limits."""
    s, meas = limit.scope, limit.measure
    if meas in ("pv01", "cs01"):
        d = m.pv01_cf
        if meas == "cs01":
            d = d[d["instrument_type"] == "CORP_BOND"]
        for key in ("desk", "book", "bucket", "rating"):
            if key in s:
                d = d[d[key] == s[key]]
        if "each" in s:
            g = d.groupby("issuer")["pv01_inr"].sum() / LAKH
            return [(_short_issuer(k), float(v)) for k, v in g.items()]
        return [("", float(d["pv01_inr"].sum() / LAKH))]
    if meas == "net_open_position":
        return [("", m.nop_usd_m)]
    if meas == "fx_delta":
        fx = m.fx.set_index("currency")
        return [("", float(fx.at[s["currency"], "delta_cr"]) if s["currency"] in fx.index else 0.0)]
    v = m.valued
    if "desk" in s:
        v = v[v["desk"] == s["desk"]]
    if "book" in s:
        v = v[v["book"] == s["book"]]
    if meas == "gross_position":
        return [("", float(v["mv_cr"].abs().sum()))]
    if meas == "equity_delta":
        return [("", float(v["mv_cr"].sum() * 0.01))]
    if meas == "issuer_exposure":
        v = v[v["instrument_type"] == "CORP_BOND"]
        if "rating" in s:
            v = v[v["rating"] == s["rating"]]
        g = v.groupby("issuer")["mv_cr"].sum()
        return [(_short_issuer(k), float(x)) for k, x in g.items()]
    if meas == "market_value":
        g = v[v["instrument_type"] == "EQUITY"].groupby("instrument_id")["mv_cr"].sum()
        return [(k, float(x)) for k, x in g.items()]
    raise LimitsConfigError(f"{limit.id}: no way to measure {meas}")   # load_limits already rejects this


def status_for(usage_pct: float) -> str:
    if usage_pct > RED_ABOVE_PCT:
        return "red"
    if usage_pct >= AMBER_FROM_PCT:
        return "amber"
    return "green"


@dataclass
class LimitResult:
    limit: Limit
    item: str              # worst issuer/stock for "each" limits, else ""
    value: float           # today's measure (signed) for that item
    usage_pct: float
    status: str
    detail: list = field(default_factory=list)   # every (item, value, usage_pct, status) for "each" limits

    @property
    def scope_text(self) -> str:
        base = scope_label(self.limit)
        return f"{base}: {self.item}" if self.item else base


def evaluate(m: Measures, limits: list[Limit]) -> list[LimitResult]:
    """Score every limit. Returned reds first, then ambers, then greens;
    within a colour, in limits.yaml order."""
    out = []
    for lim in limits:
        vals = scope_values(m, lim)
        if not vals:                     # nothing in scope today, e.g. no AA issuers
            vals = [("none held", 0.0)]
        detail = [(item, val, abs(val) / lim.value * 100.0) for item, val in vals]
        detail = [(item, val, u, status_for(u)) for item, val, u in detail]
        detail.sort(key=lambda r: (-r[2], r[0]))
        item, val, usage, status = detail[0]
        out.append(LimitResult(lim, item, val, usage, status, detail if "each" in lim.scope else []))
    return sorted(out, key=lambda r: STATUS_ORDER[r.status])

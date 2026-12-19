"""Export the latest R1 and R2 results as the data files the Treasury market risk dashboard reads.

Run with:  python -m risklab dashboard [--out <folder>]

Plain words:
- This changes no calculation. It runs R1's sensitivities and limits and R2's
  VaR, ES and SVaR with their own functions, then writes the results as six
  JSON files (ticket: tickets/R2.1.md).
- Each file is {"rows": [...], "meta": [...]}. `rows` is the table the
  dashboard draws. `meta` says which code and which run made it.
- No timestamps go inside the files, so the same commit, seed and data always
  give byte-identical files. It never writes the breach log.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

from risklab import ROOT, load_yaml
from risklab.r0.loader import DESKS, Book, BookDataError, load_book
from risklab.r1.fingerprint import fingerprint
from risklab.r1.limits import (ACTIONS, AMBER_FROM_PCT, MEASURE_LABELS, STATUS_ORDER, LimitsConfigError,
                               evaluate, load_limits, load_var_limits)
from risklab.r1.measures import compute as compute_r1
from risklab.r2.engine import TREASURY, compute as compute_r2, diversification, hs_es, hs_var, parametric_var, \
    tail_days, ten_day
from risklab.r2.history import HistoryError, load_history
from risklab.r2.limits import evaluate_var

DEFAULT_OUT = ROOT / "output" / "dashboard"
UNITS = DESKS + [TREASURY]

# The contract with the dashboard: file -> columns, in order. Changing this is a breaking change.
SCHEMA: dict[str, list[str]] = {
    "limits.json": ["id", "tier", "module", "scope", "measure", "unit", "today", "limit", "usage_pct", "status",
                    "headroom", "headroom_to_amber", "owner", "approved_by", "action"],
    "desk_risk.json": ["unit", "var_95", "var_975", "var_99", "es_975", "svar_99", "svar_to_var", "param_95",
                       "param_99", "gap_95_pct", "gap_99_pct", "var_10d_est", "svar_10d_est", "incremental_var_99",
                       "var_limit", "var_usage_pct", "var_status", "limit_id"],
    "diversification.json": ["measure", "sum_of_desks", "treasury", "benefit", "benefit_pct"],
    "scenario_pnl.json": ["window", "day", "date"] + UNITS,
    "tail_days.json": ["rank", "date", TREASURY] + DESKS,
    "run_info.json": ["key", "label", "value"],
}

WHAT = {
    "limits.json": "All limits on the as-of date (R1 sensitivities and R2 VaR) with usage and RAG status: "
                   "green below 85%, amber 85% to 100%, red above 100%.",
    "desk_risk.json": "1-day VaR (historical simulation, full revaluation), ES 97.5%, SVaR 99% on the synthetic stress "
                      "year, the parametric cross-check, sqrt(10) 10-day estimates and incremental VaR, INR crore.",
    "diversification.json": "Sum of the four desk figures vs the Treasury's own figure, INR crore.",
    "scenario_pnl.json": "Daily P&L of today's book replayed on each scenario day, INR crore (a loss is negative). "
                         "normal = 250-day window ending on the as-of date; stress = the labelled SYNTHETIC stress year.",
    "tail_days.json": "The Treasury's 3 worst days in the normal window; the 3rd is the 99% VaR.",
    "run_info.json": "Run fingerprint and conventions: the same values give identical numbers.",
}


def _r(x: float, places: int) -> float:
    """Round for display. Refuses NaN or infinity, which strict JSON can't hold."""
    x = float(x)
    if not math.isfinite(x):
        raise ValueError(f"not a finite number: {x}")
    return round(x, places) + 0.0          # + 0.0 turns -0.0 into 0.0


def incremental_var(desks, desk: str) -> float:
    """How much the firm's 99% VaR falls if this desk leaves the book.
    Firm VaR minus the VaR of (Treasury P&L - desk P&L) on each day."""
    return hs_var(desks[TREASURY], 0.99) - hs_var(desks[TREASURY] - desks[desk], 0.99)


def _sha256(rel: str) -> str:
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def build(book: Book) -> tuple[dict[str, list[dict]], dict[str, str]]:
    """Every file's rows, plus the run fingerprint. Pure: reads inputs, writes nothing."""
    fp = fingerprint()
    var_cfg = load_yaml("config/var.yaml")
    appetite = load_yaml("config/risk_appetite.yaml")

    r1_results = evaluate(compute_r1(book), load_limits())
    normal, stress = load_history("normal", book.as_of), load_history("stress", book.as_of)
    res = compute_r2(book, normal, stress)
    r2_results = evaluate_var(res.var_99, load_var_limits())

    # ---- limits: R2 VaR first, then R1, then sorted red > amber > green, highest usage first
    limits = []
    for module, results in (("R2 VaR", r2_results), ("R1 sensitivity", r1_results)):
        for r in results:
            lim, today = r.limit, abs(r.value)
            limits.append({
                "id": lim.id, "tier": int(lim.tier), "module": module, "scope": r.scope_text,
                "measure": MEASURE_LABELS[lim.measure], "unit": lim.unit,
                "today": _r(today, 2), "limit": _r(lim.value, 2), "usage_pct": _r(r.usage_pct, 1), "status": r.status,
                "headroom": _r(lim.value - today, 2),
                "headroom_to_amber": _r(lim.value * AMBER_FROM_PCT / 100.0 - today, 2),
                "owner": lim.owner, "approved_by": lim.approved_by,
                "action": ACTIONS.get(r.status, "green: no action"),
            })
    limits.sort(key=lambda x: (STATUS_ORDER[x["status"]], -x["usage_pct"]))

    # ---- risk by desk and for the Treasury
    var_limit = {r.limit.scope.get("desk", TREASURY): r for r in r2_results}
    desk_risk = []
    for unit in UNITS:
        p, sp = res.desks[unit], res.stress_desks[unit]
        v95, v99, sv99 = hs_var(p, 0.95), hs_var(p, 0.99), hs_var(sp, 0.99)
        par95 = parametric_var(res.exposures.loc[unit], res.cov, confidence=0.95)
        par99 = parametric_var(res.exposures.loc[unit], res.cov, confidence=0.99)
        lr = var_limit[unit]
        desk_risk.append({
            "unit": unit, "var_95": _r(v95, 2), "var_975": _r(hs_var(p, 0.975), 2), "var_99": _r(v99, 2),
            "es_975": _r(hs_es(p), 2), "svar_99": _r(sv99, 2), "svar_to_var": _r(sv99 / v99, 2),
            "param_95": _r(par95, 2), "param_99": _r(par99, 2),
            "gap_95_pct": _r((v95 / par95 - 1) * 100, 1), "gap_99_pct": _r((v99 / par99 - 1) * 100, 1),
            "var_10d_est": _r(ten_day(v99), 2), "svar_10d_est": _r(ten_day(sv99), 2),
            "incremental_var_99": _r(v99 if unit == TREASURY else incremental_var(res.desks, unit), 2),
            "var_limit": _r(lr.limit.value, 2), "var_usage_pct": _r(lr.usage_pct, 1), "var_status": lr.status,
            "limit_id": lr.limit.id,
        })

    div = [{"measure": k, "sum_of_desks": _r(v["sum_of_desks"], 2), "treasury": _r(v["treasury"], 2),
            "benefit": _r(v["benefit"], 2), "benefit_pct": _r(v["benefit_pct"], 1)}
           for k, v in diversification(res.desks).items()]

    pnl = [{"window": window, "day": i, "date": str(day), **{u: _r(row[u], 4) for u in UNITS}}
           for window, frame in (("normal", res.desks), ("stress", res.stress_desks))
           for i, (day, row) in enumerate(frame.iterrows(), start=1)]

    tail = [{"rank": i, "date": str(day), **{u: _r(row[u], 2) for u in [TREASURY] + DESKS}}
            for i, (day, row) in enumerate(tail_days(res.desks).iterrows(), start=1)]

    s = var_cfg["stress"]
    run_info = [
        ("as_of", "As-of date", str(book.as_of)),
        ("seed", "Seed", str(book.seed)),
        ("commit", "Code (git commit)", fp["commit"]),
        ("python", "Python and libraries",
         f"Python {fp['python']}, numpy {fp['numpy']}, pandas {fp['pandas']}, scipy {fp['scipy']}"),
        ("fx_snapshot", "FX snapshot (Fed H.10)", f"{book.fx_snapshot} sha256 {book.fx_snapshot_sha256}"),
        ("normal_history", "Normal history file",
         f"{var_cfg['files']['normal']} sha256 {_sha256(var_cfg['files']['normal'])}"),
        ("stress_history", "Stress history file",
         f"{var_cfg['files']['stress']} sha256 {_sha256(var_cfg['files']['stress'])}"),
        ("positions", "Positions", f"{len(book.positions)} trades across {len(DESKS)} desks (SYNTHETIC)"),
        ("method", "Official VaR method",
         "Historical simulation with full revaluation (R0 pricer, as-of date, no carry or roll-down)"),
        ("window", "Window", f"{var_cfg['window_days']} business days ending on the as-of date"),
        ("ranks", "Ranked-day rule",
         "rank = N x (1 - confidence), rounded up: 95% -> 13th worst, 97.5% -> 7th, 99% -> 3rd"),
        ("es", "ES 97.5%", "average loss on the 6 worst days"),
        ("stress_recipe", "Stress year",
         f"Student-t, {s['degrees_of_freedom']} degrees of freedom, volatility x {s['vol_multiplier']}, "
         f"correlations {s['within_class_move_to_1']:.0%} of the way to 1 inside an asset class, "
         f"x {s['cross_class_multiplier']} across (SYNTHETIC)"),
        ("tier1", "Tier 1 capital (assumed)", f"INR {appetite['tier_1_capital']['value']:,} crore (SYNTHETIC)"),
        ("appetite", "VaR appetite rule", appetite["var_appetite"]["rule"]),
        ("rag", "RAG rule", "green below 85%, amber 85% to 100% inclusive, red above 100%; colour from unrounded usage"),
    ]
    files = {
        "limits.json": limits, "desk_risk.json": desk_risk, "diversification.json": div,
        "scenario_pnl.json": pnl, "tail_days.json": tail,
        "run_info.json": [{"key": k, "label": lbl, "value": v} for k, lbl, v in run_info],
    }
    for name, rows in files.items():          # the contract, checked before anything is written
        bad = [r for r in rows if list(r) != SCHEMA[name]]
        if bad:
            raise ValueError(f"{name}: columns {list(bad[0])} don't match the contract {SCHEMA[name]}")
    return files, fp


def render(name: str, rows: list[dict], fp: dict, book: Book) -> str:
    """One file's text: strict JSON, keys in contract order, no timestamps."""
    meta = [
        {"label": "risklab/dashboard/export.py", "value": Path(__file__).read_text(encoding="utf-8"),
         "type": "code", "lang": "python"},
        {"label": "Run", "value": f"python -m risklab dashboard · risk-lab git {fp['commit']} · "
                                  f"as-of {book.as_of} · seed {book.seed}"},
        {"label": "What", "value": WHAT[name]},
    ]
    return json.dumps({"rows": rows, "meta": meta}, ensure_ascii=False, indent=1, allow_nan=False) + "\n"


def write(files: dict[str, list[dict]], fp: dict, book: Book, out_dir: Path) -> list[tuple[Path, int, str]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, rows in files.items():
        text = render(name, rows, fp, book).encode("utf-8")
        path = out_dir / name
        path.write_bytes(text)
        written.append((path, len(rows), hashlib.sha256(text).hexdigest()))
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m risklab dashboard",
                                 description="Write the dashboard's six data files from the latest R1 and R2 results.")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder to write to (default: output/dashboard)")
    args = ap.parse_args(argv or [])
    try:
        book = load_book()
        files, fp = build(book)
    except (BookDataError, HistoryError, LimitsConfigError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    out = args.out if args.out.is_absolute() else Path.cwd() / args.out
    written = write(files, fp, book, out)

    firm = next(r for r in files["desk_risk.json"] if r["unit"] == TREASURY)
    n = {c: sum(r["status"] == c for r in files["limits.json"]) for c in ("red", "amber", "green")}
    shown = out.relative_to(ROOT) if out.is_relative_to(ROOT) else out
    lines = [
        "Dashboard export (SYNTHETIC book, Synthetic Bank Ltd Treasury)",
        f"As-of date : {book.as_of}    Seed: {book.seed}    Code: git {fp['commit']}",
        f"Firm 1-day 99% VaR INR {firm['var_99']:.2f} cr ({firm['var_usage_pct']:.1f}% of limit) · "
        f"ES 97.5% {firm['es_975']:.2f} · SVaR 99% {firm['svar_99']:.2f}",
        f"Limits: {n['red']} red, {n['amber']} amber, {n['green']} green",
        "",
        f"Wrote {len(written)} files to {shown}/",
    ]
    lines += [f"  {p.name:<22}{rows:>5} rows  sha256 {sha[:12]}" for p, rows, sha in written]
    if fp["commit"].endswith("-dirty") or fp["commit"] == "unknown":
        lines += ["", "WARNING: the code has uncommitted changes (or no git), so these files can't be tied to a commit.",
                  "Commit first if the dashboard will be shared or reviewed."]
    lines += ["", "To refresh the dashboard, replace each file in its Sources panel (or ask Claude to upload them).",
              "The breach log was not touched: run r1 and r2 for that."]
    print("\n".join(lines))
    return 0

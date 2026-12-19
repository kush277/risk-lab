"""Print the R2 report: VaR, ES and SVaR by desk and for the Treasury, with limits.

Run with:  python -m risklab r2
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from risklab import ROOT, load_yaml
from risklab.r0.loader import DESKS, Book, BookDataError, load_book
from risklab.r1.breach_log import DEFAULT_PATH, write_breach_log
from risklab.r1.fingerprint import fingerprint
from risklab.r1.limits import AMBER_FROM_PCT, MEASURE_LABELS, LimitResult, LimitsConfigError, load_var_limits
from risklab.r2.engine import VarResult, compute, diversification, hs_es, hs_var, parametric_var, tail_days, ten_day
from risklab.r2.generate import KINDS
from risklab.r2.history import HistoryError, load_history, position_factors
from risklab.r2.limits import evaluate_var, firm_hit_without_desk

RULE = "-" * 100


def _generator_line(cfg: dict, kind: str) -> str:
    g = cfg[kind]
    text = (f"{cfg['window_days']} days, Student-t, {g['degrees_of_freedom']} degrees of freedom, "
            f"volatility x {g['vol_multiplier']}, random stream {g['stream']}")
    if kind == "stress":
        text += (f",\n                 correlations {g['within_class_move_to_1']:.0%} of the way to 1 inside an asset "
                 f"class, x {g['cross_class_multiplier']} across (cap +/-{g['cross_class_cap']})")
    return text


def _header(book: Book, cfg: dict) -> list[str]:
    fp = fingerprint()
    out = [
        "R2 - VaR, Expected Shortfall and Stressed VaR (SYNTHETIC book, Synthetic Bank Ltd Treasury)",
        f"As-of date   : {book.as_of.isoformat()}",
        f"Seed         : {book.seed}",
        f"FX snapshot  : {book.fx_snapshot} (Fed H.10, sha256 {book.fx_snapshot_sha256[:12]})",
        f"Code         : git {fp['commit']}",
        f"Python       : {fp['python']}   numpy {fp['numpy']}   pandas {fp['pandas']}   scipy {fp['scipy']}",
        "",
        "Synthetic market history (settings in config/var.yaml)",
    ]
    for kind in KINDS:
        path = cfg["files"][kind]
        out += [f"  {kind.capitalize():<7}: {path}",
                f"           sha256 {hashlib.sha256((ROOT / path).read_bytes()).hexdigest()}",
                f"           {_generator_line(cfg, kind)}"]
    return out + _conventions(cfg)


def _conventions(cfg: dict) -> list[str]:
    out = [
        "",
        "Conventions",
        "  Method   : historical simulation (HS) with full revaluation is the official VaR: every position is",
        "             repriced with the R0 pricer on the as-of date (no carry or roll-down). P&L = scenario value",
        "             - today's value, in INR crore; a loss is negative.",
        "  Window   : 250 business days (Mon-Fri) ending on the as-of date.",
        "  VaR      : the ranked worst day: 95% -> 13th worst, 97.5% -> 7th, 99% -> 3rd.",
        "             Tied days count as separate days.",
        "  ES 97.5% : the average loss on the 6 worst days.",
        "  Signs    : VaR, ES and SVaR print as positive INR crore, labelled \"loss\". 1-day is the official horizon.",
        "  Mapping  : a G-sec or T-bill yield moves by the curve change at its maturity (days / 365; before 3M use",
        "             3M, after 30Y use 30Y). A corporate bond adds its rating's spread change. FX and shares",
        "             move by their own % change.",
        "  Treasury : VaR and ES come from the Treasury's summed P&L each day, never from adding the desk figures.",
        "",
        f"  {'Risk factor':<14}{'Shock type':<15}{'Daily vol':>10}{'lh_days':>9}  Source",
    ]
    for f in cfg["factors"]:
        shock, unit = {"bp": ("absolute, bp", " bp"), "pct": ("relative, %", "%")}[f["shock"]]
        vol = f"{f['vol']:.2f}{unit}"
        out.append(f"  {f['name']:<14}{shock:<15}{vol:>10}{f['lh_days']:>9}  {f['source']}")
    return out


def _var(desks) -> list[str]:
    out = ["", RULE, "1. 1-day VaR and ES, historical simulation with full revaluation (loss, INR crore)", RULE,
           f"{'Desk':<10}{'VaR 95%':>10}{'VaR 97.5%':>11}{'VaR 99%':>10}{'ES 97.5%':>11}"]
    for unit, p in desks.items():
        out.append(f"{unit:<10}{hs_var(p, 0.95):>10.2f}{hs_var(p, 0.975):>11.2f}{hs_var(p, 0.99):>10.2f}"
                   f"{hs_es(p):>11.2f}")
    return out + ["VaR = the 13th, 7th and 3rd worst of 250 days. ES = the average of the 6 worst.",
                  "The Treasury line uses the Treasury's own summed P&L each day, not the sum of the desk figures."]


def render_diversification(d: dict) -> list[str]:
    out = ["", RULE, "2. Diversification (loss, INR crore)", RULE,
           f"{'Measure':<10}{'Sum of 4 desks':>16}{'Treasury':>11}{'Benefit':>10}{'Benefit %':>11}"]
    for name, r in d.items():
        out.append(f"{name:<10}{r['sum_of_desks']:>16.2f}{r['treasury']:>11.2f}{r['benefit']:>10.2f}"
                   f"{r['benefit_pct']:>10.1f}%")
    if d["VaR 99%"]["treasury"] > d["VaR 99%"]["sum_of_desks"]:
        out.append("FLAG: Treasury VaR is above the sum of the desk VaRs. Historical VaR can do this; ES can't.")
    return out


def _parametric(desks, desk_exp, cov) -> list[str]:
    out = ["", RULE, "3. Cross-check: historical simulation (HS, official) vs parametric VaR (loss, INR crore)", RULE,
           f"{'':<10}{'---------- 95% ----------':>30}{'---------- 99% ----------':>30}",
           f"{'Desk':<10}" + f"{'HS':>10}{'Parametric':>12}{'Gap':>8}" * 2]
    for unit, p in desks.items():
        line = f"{unit:<10}"
        for c in (0.95, 0.99):
            hs, par = hs_var(p, c), parametric_var(desk_exp.loc[unit], cov, confidence=c)
            line += f"{hs:>10.2f}{par:>12.2f}" + f"{(hs / par - 1) * 100:+.1f}%".rjust(8)
        out.append(line)
    return out + ["Gap = HS / parametric - 1. Parametric = z x volatility (z 1.6449 at 95%, 2.3263 at 99%) from R1",
                  "sensitivities and the normal window's covariances. It assumes a bell curve and straight-line P&L."]


def _svar(r: VarResult) -> list[str]:
    out = ["", RULE, "4. Stressed VaR: today's positions on the SYNTHETIC stress year (loss, INR crore)", RULE,
           f"{'Desk':<10}{'VaR 99%':>10}{'SVaR 99%':>11}{'SVaR / VaR':>12}"]
    for unit in r.desks:
        v, sv = r.var_99[unit], r.svar_99[unit]
        out.append(f"{unit:<10}{v:>10.2f}{sv:>11.2f}{sv / v:>11.2f}x")
    return out


def _ten_day(r: VarResult) -> list[str]:
    out = ["", RULE, "5. 10-day figures (loss, INR crore)", RULE,
           "VaR column : 10-day VaR 99%: estimate (√10 scaling)",
           "SVaR column: 10-day SVaR 99%: estimate (√10 scaling)",
           f"{'Desk':<10}{'10d VaR est.':>14}{'10d SVaR est.':>15}"]
    out += [f"{u:<10}{ten_day(r.var_99[u]):>14.2f}{ten_day(r.svar_99[u]):>15.2f}" for u in r.desks]
    return out


def _tail(r: VarResult) -> list[str]:
    out = ["", RULE, "6. Treasury tail days: the 3 worst days of the normal window (P&L, INR crore; a loss is negative)", RULE,
           f"{'Date':<12}{'Treasury':>10}" + "".join(f"{d:>10}" for d in DESKS)]
    for day, p in tail_days(r.desks).iterrows():
        out.append(f"{day:<12}{p['Treasury']:>10.2f}" + "".join(f"{p[d]:>10.2f}" for d in DESKS))
    return out + ["The 3rd worst day is the Treasury's 99% VaR."]


def _shortcut(gap: dict) -> list[str]:
    return ["", RULE, "7. Full revaluation vs the PV01 shortcut (Rates desk, normal window)", RULE,
            f"Biggest gap: {gap['day']}. Full revaluation P&L INR {gap['full_cr']:.4f} cr, PV01 x move "
            f"INR {gap['shortcut_cr']:.4f} cr.",
            f"Gap INR {gap['gap_cr']:.4f} cr = {gap['gap_pct']:.2f}% of that day's P&L (bond prices bend: convexity)."]


def render_limits(results: list[LimitResult]) -> list[str]:
    """Same columns and bands as the R1 limit table."""
    n = {c: sum(r.status == c for r in results) for c in ("red", "amber", "green")}
    out = ["", RULE,
           f"8. VaR limits (RAG)   {n['red']} red, {n['amber']} amber, {n['green']} green   "
           f"(green < {AMBER_FROM_PCT:.0f}%, amber {AMBER_FROM_PCT:.0f}-100%, red > 100%)", RULE,
           f"{'Id':<15}{'Scope':<18}{'Measure':<16}{'Unit':<12}{'Today':>8}{'Limit':>8}{'Use %':>8}  Status"]
    for r in results:
        lim = r.limit
        out.append(f"{lim.id:<15}{r.scope_text:<18}{MEASURE_LABELS[lim.measure]:<16}{lim.unit:<12}"
                   f"{r.value:>8.2f}{lim.value:>8.2f}{r.usage_pct:>8.1f}  {r.status.upper()}")
    out.append("Limits were set from appetite and business plan before the first run. A breach is reported, not resized.")
    if firm_hit_without_desk(results):
        out.append("Firm limit hit with no desk in breach: ALCO decides which desk cuts")
    return out


def _breaches(path: Path, n_rows: int) -> list[str]:
    rel = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
    return ["", f"Breach log: {n_rows} row(s) for this date written to {rel} (replaces only R2's rows; R1's stay)."]


def render(book: Book, r: VarResult, results: list[LimitResult]) -> str:
    return "\n".join(_header(book, load_yaml("config/var.yaml")) + _var(r.desks)
                     + render_diversification(diversification(r.desks)) + _parametric(r.desks, r.exposures, r.cov)
                     + _svar(r) + _ten_day(r) + _tail(r) + _shortcut(r.shortcut_gap) + render_limits(results))


def main(argv: list[str] | None = None, breach_log_path: Path | None = None) -> int:
    try:
        book = load_book()
        limits = load_var_limits()
        position_factors(book)
        normal = load_history("normal", book.as_of)
        stress = load_history("stress", book.as_of)
    except (BookDataError, HistoryError, LimitsConfigError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    r = compute(book, normal, stress)
    results = evaluate_var(r.var_99, limits)
    path = breach_log_path or DEFAULT_PATH
    written = write_breach_log(book.as_of, results, path, module="r2")
    print(render(book, r, results) + "\n" + "\n".join(_breaches(path, len(written))))
    return 0

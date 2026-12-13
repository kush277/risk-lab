"""Print the R1 report: run fingerprint, sensitivities by desk, and limits.

Run with:  python -m risklab r1
"""
from __future__ import annotations

import sys

from pathlib import Path

from risklab import ROOT
from risklab.r0.loader import Book, BookDataError, load_book
from risklab.r1.breach_log import DEFAULT_PATH, write_breach_log
from risklab.r1.fingerprint import fingerprint
from risklab.r1.limits import (AMBER_FROM_PCT, MEASURE_LABELS, LimitResult, LimitsConfigError,
                               evaluate, load_limits)
from risklab.r1.measures import BUCKET_NOTE, VERTEX_BUCKET, Measures, compute

RULE = "-" * 72


def _header(book: Book) -> list[str]:
    fp = fingerprint()
    return [
        "R1 - Sensitivities and limits (SYNTHETIC book, Synthetic Bank Ltd Treasury)",
        f"As-of date   : {book.as_of.isoformat()}",
        f"Seed         : {book.seed}",
        f"FX snapshot  : {book.fx_snapshot} (Fed H.10, sha256 {book.fx_snapshot_sha256[:12]})",
        f"Code         : git {fp['commit']}",
        f"Python       : {fp['python']}   numpy {fp['numpy']}   pandas {fp['pandas']}   scipy {fp['scipy']}",
        "",
        "Conventions",
        "  Bump   : move one input 1 bp (or 1%) down and up, reprice, average the two (central difference).",
        "  Units  : PV01, CS01 in INR lakh per bp | FX and equity delta in INR crore per 1% |",
        "           net open position in USD million | gross position, issuer exposure in INR crore.",
        "  Signs  : PV01, CS01 > 0 = gain if yields/spreads fall 1 bp | FX delta > 0 = gain if the rupee",
        "           weakens 1% | equity delta > 0 = gain if the share price rises 1%.",
        "  Mapping: each cash flow split between the two nearest vertices by calendar time (days / 365).",
        "           Netting allowed inside a bucket, never across buckets.",
    ]


def _rates(m: Measures) -> list[str]:
    out = ["", RULE, f"1. Rates desk PV01 (INR lakh per bp)          Total {m.pv01_total():>10.2f}", RULE,
           f"{'Vertex':<8}{'Bucket':<8}{'PV01':>10}"]
    for vertex, v in m.pv01_by_vertex().items():
        out.append(f"{vertex:<8}{VERTEX_BUCKET[vertex]:<8}{v:>10.2f}")
    out += ["", f"{'Bucket':<16}{'PV01':>10}"]
    out += [f"{b:<16}{v:>10.2f}" for b, v in m.pv01_by_bucket().items()]
    out += ["", f"{'Book':<16}{'PV01':>10}"]
    out += [f"{b:<16}{v:>10.2f}" for b, v in m.pv01_by_book().items()]
    out += ["", BUCKET_NOTE]
    return out


def _credit(m: Measures) -> list[str]:
    out = ["", RULE, f"2. Credit desk CS01 (INR lakh per bp, spread bump, G-sec curve held)  Total {m.cs01_total():>8.2f}",
           RULE, f"{'Rating':<8}{'CS01':>10}"]
    out += [f"{r:<8}{v:>10.2f}" for r, v in m.cs01_by_rating().items()]
    rb = m.cs01_rating_bucket()
    out += ["", "Rating x bucket", f"{'Rating':<8}" + "".join(f"{b:>10}" for b in rb.columns) + f"{'Total':>10}"]
    for rating, row in rb.iterrows():
        out.append(f"{rating:<8}" + "".join(f"{v:>10.2f}" for v in row) + f"{row.sum():>10.2f}")
    out += ["", f"{'Book':<16}{'CS01':>10}"]
    out += [f"{b:<16}{v:>10.2f}" for b, v in m.cs01_by_book().items()]
    out += ["", f"{'Issuer (largest first)':<32}{'Rating':<8}{'Trades':<14}{'CS01':>8}"]
    for r in m.cs01_by_issuer().itertuples():
        out.append(f"{r.issuer:<32}{r.rating:<8}{r.trades:<14}{r.cs01:>8.2f}")
    return out


def _hedge(m: Measures) -> list[str]:
    out = ["", RULE, "3. 'Rate-hedged, credit open' check (CS01 >= 10 and |net rate PV01| <= 25% of CS01)", RULE,
           f"{'Desk':<10}{'CS01':>10}{'Net PV01':>12}  Flag"]
    for r in m.hedge_flags.itertuples():
        out.append(f"{r.desk:<10}{r.cs01:>10.2f}{r.net_rate_pv01:>12.2f}  {'FLAGGED' if r.flagged else '-'}")
    n = int(m.hedge_flags["flagged"].sum())
    out.append("No desk is flagged." if n == 0 else f"{n} desk(s) flagged: rate risk hedged, spread risk open.")
    return out


def _fx(m: Measures) -> list[str]:
    out = ["", RULE, "4. FX desk", RULE, f"{'Currency':<10}{'MV (INR cr)':>14}{'MV (USD m)':>14}{'Delta (cr/1%)':>16}"]
    for r in m.fx.itertuples():
        out.append(f"{r.currency:<10}{r.mv_inr / 1e7:>14,.2f}{r.mv_usd / 1e6:>14.2f}{r.delta_cr:>16.2f}")
    out += [f"{'Total':<10}{m.fx['mv_inr'].sum() / 1e7:>14,.2f}{m.fx['mv_usd'].sum() / 1e6:>14.2f}"
            f"{m.fx_delta_total():>16.2f}",
            f"Net open position: USD {m.nop_usd_m:.2f} m (larger of total longs and total shorts)",
            "EUR/INR is the H.10 cross rate: USD/INR / EUR per USD."]
    return out


def _equity(m: Measures) -> list[str]:
    out = ["", RULE, "5. Equity desk", RULE, f"{'Book':<16}{'Delta (cr/1%)':>16}"]
    out += [f"{b:<16}{v:>16.2f}" for b, v in m.equity_delta_by_book().items()]
    out.append(f"{'Total':<16}{m.equity_delta_total():>16.2f}")
    top = m.stock_mv().iloc[0]
    out += [f"Gross position: INR {m.equity_gross_cr():,.2f} cr",
            f"Largest single stock: {top.instrument_id} INR {top.mv_cr:,.2f} cr ({top.share_pct:.1f}% of the desk)"]
    return out


def _linearity(m: Measures) -> list[str]:
    c = m.convexity
    return ["", RULE, "6. Linear vs curved", RULE,
            "Linear (exact for any size of move): FX delta, net open position, equity delta, gross position,",
            "  issuer exposure. A 5% move gives exactly 5 x the 1% delta.",
            "Curved (good for small moves only): PV01 and CS01. Bond prices bend (convexity), so for a",
            "  large rise in yields the real loss is smaller than the PV01 estimate.",
            f"  Example {c['trade_id']} (30Y G-sec), yields +{c['shift_bp']:.0f} bp: PV01 estimate loss "
            f"INR {c['linear_loss_cr']:.2f} cr, full reprice loss INR {c['full_loss_cr']:.2f} cr."]


def _fmt(v: float) -> str:
    return f"{v:,.2f}"


def _limits(results: list[LimitResult]) -> list[str]:
    n = {c: sum(r.status == c for r in results) for c in ("red", "amber", "green")}
    out = ["", RULE,
           f"7. Limits (RAG)   {n['red']} red, {n['amber']} amber, {n['green']} green   "
           f"(green < {AMBER_FROM_PCT:.0f}%, amber {AMBER_FROM_PCT:.0f}-100%, red > 100%)",
           RULE,
           f"{'Id':<14}{'Scope':<34}{'Measure':<22}{'Unit':<18}{'Today':>10}{'Limit':>10}{'Use %':>8}  Status"]
    for r in results:
        lim = r.limit
        out.append(f"{lim.id:<14}{r.scope_text:<34}{MEASURE_LABELS[lim.measure]:<22}{lim.unit:<18}"
                   f"{_fmt(r.value):>10}{_fmt(lim.value):>10}{r.usage_pct:>8.1f}  {r.status.upper()}")
    out.append("Usage = |today| / limit. Each-issuer and each-stock rows show the worst one; all are listed below.")
    for r in results:
        if not r.detail:
            continue
        lim = r.limit
        out += ["", f"{lim.id} detail: {MEASURE_LABELS[lim.measure]} per {lim.scope['each']} "
                    f"({lim.unit}, limit {_fmt(lim.value)} each)",
                f"  {'Name':<24}{'Today':>10}{'Use %':>8}  Status"]
        out += [f"  {item:<24}{_fmt(val):>10}{u:>8.1f}  {st.upper()}" for item, val, u, st in r.detail]
    return out


def _breaches(path: Path, written) -> list[str]:
    rel = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
    if len(written) == 0:
        return ["", f"Breach log: no amber or red today; {rel} has no rows for this date."]
    return ["", f"Breach log: {len(written)} row(s) for this date written to {rel} "
                f"(replacing any earlier rows for the same date)."]


def render(book: Book, m: Measures, results: list[LimitResult] | None = None) -> str:
    lines = _header(book) + _rates(m) + _credit(m) + _hedge(m) + _fx(m) + _equity(m) + _linearity(m)
    if results is not None:
        lines += _limits(results)
    return "\n".join(lines)


def main(argv: list[str] | None = None, breach_log_path: Path | None = None) -> int:
    try:
        book = load_book()
        limits = load_limits()
    except (BookDataError, LimitsConfigError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    m = compute(book)
    results = evaluate(m, limits)
    path = breach_log_path or DEFAULT_PATH
    written = write_breach_log(book.as_of, results, path)
    print(render(book, m, results) + "\n" + "\n".join(_breaches(path, written)))
    return 0

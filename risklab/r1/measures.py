"""R1 measures: how much each desk gains or loses when one market price moves.

Plain-words summary of each measure (units and signs as in tickets/R1.md):

- PV01 (rates): move a bond's yield 1 bp down and 1 bp up, reprice, and take
  half the difference ("central difference"). Positive = gain if yields fall.
  Done per cash flow, so each cash flow's PV01 can be placed on the curve
  vertices (3M ... 30Y) by its calendar time. In ₹ lakh per bp.
- CS01 (credit): the same 1 bp bump on a corporate bond, read as a move in its
  spread over G-secs with the G-sec curve held still. Because each bond has one
  yield, a corporate bond's CS01 equals its rate PV01. In ₹ lakh per bp.
- FX delta: gain if the rupee weakens 1% against that currency
  = INR market value x 1%. In ₹ crore per 1%.
- Net open position: the larger of total longs and total shorts across
  currencies, in USD million.
- Equity delta: gain if the share price rises 1% = market value x 1%.
  In ₹ crore per 1%. Gross position = sum of |market value|, in ₹ crore.
- Issuer exposure: net market value of an issuer's bonds (as if recovery on
  default were zero), in ₹ crore.
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from datetime import date

import pandas as pd

from risklab.r0.loader import DESKS, Book
from risklab.r0.pricing import bond_price, coupon_dates, tbill_price, year_fraction
from risklab.r0.report import value_positions

CRORE = 10_000_000
LAKH = 100_000
BUMP_BP = 1.0                 # size of the yield bump, in basis points
BUMP_PCT = BUMP_BP / 100.0    # the same bump in yield percent (1 bp = 0.01%)

VERTICES = ["3M", "6M", "1Y", "2Y", "3Y", "5Y", "10Y", "15Y", "20Y", "30Y"]
VERTEX_YEARS = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 15.0, 20.0, 30.0]
BUCKETS = ["0-1Y", "1-5Y", "5-10Y", "10Y+"]
VERTEX_BUCKET = {"3M": "0-1Y", "6M": "0-1Y", "1Y": "0-1Y",
                 "2Y": "1-5Y", "3Y": "1-5Y", "5Y": "1-5Y",
                 "10Y": "5-10Y",
                 "15Y": "10Y+", "20Y": "10Y+", "30Y": "10Y+"}
BUCKET_NOTE = ("Buckets: 0-1Y = 3M, 6M, 1Y | 1-5Y = 2Y, 3Y, 5Y | 5-10Y = 10Y | 10Y+ = 15Y, 20Y, 30Y.\n"
               "The 10Y vertex collects cash flows from 5Y to 15Y but is reported in 5-10Y.")

BOND_TYPES = {"GSEC", "TBILL", "CORP_BOND"}
HEDGE_FLAG_MIN_CS01_LAKH = 10.0     # flag only desks with real credit risk
HEDGE_FLAG_MAX_RATE_SHARE = 0.25    # net rate PV01 at most 25% of CS01 -> "rate-hedged, credit open"


# ---------------------------------------------------------------- cash flows

@dataclass(frozen=True)
class CashFlow:
    pay_date: date
    amount: float        # per 100 face
    years: float         # calendar time to payment: actual days / 365 (used for vertex mapping)


def bond_cash_flows(inst: pd.Series, instrument_type: str, settle: date) -> list[CashFlow]:
    """Remaining cash flows of one bond, per 100 face."""
    maturity = date.fromisoformat(inst.maturity_date)
    if instrument_type == "TBILL":
        return [CashFlow(maturity, 100.0, (maturity - settle).days / 365.0)]
    freq = int(inst.coupon_freq)
    _, future = coupon_dates(maturity, freq, settle)
    coupon = float(inst.coupon_pct) / freq
    return [CashFlow(d, coupon + (100.0 if d == maturity else 0.0), (d - settle).days / 365.0) for d in future]


def cash_flow_pv(cf: CashFlow, inst: pd.Series, instrument_type: str, yield_pct: float, settle: date) -> float:
    """Present value of one cash flow at the bond's own yield, using the same
    discounting as the R0 pricer (bond's own day count and frequency), so the
    cash-flow PVs add up exactly to the R0 full price."""
    if instrument_type == "TBILL":
        return tbill_price(yield_pct, cf.pay_date, settle) * cf.amount / 100.0
    freq = int(inst.coupon_freq)
    t = year_fraction(settle, cf.pay_date, inst.day_count)
    return cf.amount / (1.0 + yield_pct / 100.0 / freq) ** (freq * t)


def central_pv01(pv_at) -> float:
    """Central difference: (value with yield 1 bp lower - value 1 bp higher) / 2.
    Positive means a gain when yields fall."""
    return (pv_at(-BUMP_PCT) - pv_at(+BUMP_PCT)) / 2.0


def vertex_weights(years: float) -> dict[str, float]:
    """Split a cash flow between the two nearest vertices by linear
    interpolation in time. Before 3M: all to 3M. After 30Y: all to 30Y."""
    if years <= VERTEX_YEARS[0]:
        return {VERTICES[0]: 1.0}
    if years >= VERTEX_YEARS[-1]:
        return {VERTICES[-1]: 1.0}
    hi = bisect_left(VERTEX_YEARS, years)      # first vertex at or after `years`
    if VERTEX_YEARS[hi] == years:
        return {VERTICES[hi]: 1.0}
    lo = hi - 1
    w_hi = (years - VERTEX_YEARS[lo]) / (VERTEX_YEARS[hi] - VERTEX_YEARS[lo])
    return {VERTICES[lo]: 1.0 - w_hi, VERTICES[hi]: w_hi}


# ---------------------------------------------------------------- PV01 / CS01

def bond_pv01_by_vertex(book: Book) -> pd.DataFrame:
    """One row per bond trade x vertex: the trade's PV01 (in INR per bp)
    that lands on that vertex. CORP_BOND rows double as CS01."""
    rows = []
    for r in book.positions.itertuples():
        if r.instrument_type not in BOND_TYPES:
            continue
        inst = book.instruments.loc[r.instrument_id]
        y = book.market_data[(r.instrument_id, "yield_pct")]
        for cf in bond_cash_flows(inst, r.instrument_type, book.as_of):
            per_100 = central_pv01(lambda dy: cash_flow_pv(cf, inst, r.instrument_type, y + dy, book.as_of))
            pv01_inr = per_100 / 100.0 * r.notional
            for vertex, w in vertex_weights(cf.years).items():
                rows.append(dict(trade_id=r.trade_id, desk=r.desk, book=r.book,
                                 instrument_type=r.instrument_type, instrument_id=r.instrument_id,
                                 issuer=inst.issuer, rating=inst.rating, pay_date=cf.pay_date,
                                 years=cf.years, vertex=vertex, bucket=VERTEX_BUCKET[vertex],
                                 weight=w, pv01_inr=pv01_inr * w))
    return pd.DataFrame(rows)


def _trade_full_value_inr(book: Book, trade_id: str):
    """Return (value_at(yield_pct) in INR, today's yield) for one bond trade,
    priced with the R0 pricer on the whole bond (no cash-flow split)."""
    r = book.positions.set_index("trade_id").loc[trade_id]
    inst = book.instruments.loc[r.instrument_id]
    mat = date.fromisoformat(inst.maturity_date)

    def value_at(yield_pct: float) -> float:
        if r.instrument_type == "TBILL":
            price = tbill_price(yield_pct, mat, book.as_of)
        else:
            price = bond_price(float(inst.coupon_pct), mat, int(inst.coupon_freq), inst.day_count,
                               yield_pct, book.as_of).full
        return price / 100.0 * r.notional

    return value_at, book.market_data[(r.instrument_id, "yield_pct")]


def full_reprice_pv01_inr(book: Book, trade_id: str) -> float:
    """PV01 of a whole trade by repricing the whole bond 1 bp down and up.
    Independent of the cash-flow split; used by the cross-check tests."""
    value_at, y = _trade_full_value_inr(book, trade_id)
    return central_pv01(lambda dy: value_at(y + dy))


def bond_value_change_inr(book: Book, trade_id: str, shift_bp: float) -> float:
    """Full revaluation P&L of a bond trade if its yield moves by shift_bp."""
    value_at, y = _trade_full_value_inr(book, trade_id)
    return value_at(y + shift_bp / 100.0) - value_at(y)


# ---------------------------------------------------------------- the R1 result

@dataclass
class Measures:
    valued: pd.DataFrame       # R0 valuation, one row per trade
    pv01_cf: pd.DataFrame      # bond PV01 per trade x vertex, INR per bp
    fx: pd.DataFrame           # per currency: mv_inr, mv_usd, delta_cr
    equity: pd.DataFrame       # per trade: book, stock, mv_cr, delta_cr
    nop_usd_m: float
    hedge_flags: pd.DataFrame  # per desk: cs01, net rate pv01, flagged
    convexity: dict            # T0007 check: 100 bp loss vs 100 x PV01

    # ---- rates PV01 (Rates desk) ----
    def rates(self) -> pd.DataFrame:
        return self.pv01_cf[self.pv01_cf["desk"] == "Rates"]

    def pv01_by_vertex(self) -> pd.Series:
        return (self.rates().groupby("vertex")["pv01_inr"].sum() / LAKH).reindex(VERTICES, fill_value=0.0)

    def pv01_by_bucket(self) -> pd.Series:
        return (self.rates().groupby("bucket")["pv01_inr"].sum() / LAKH).reindex(BUCKETS, fill_value=0.0)

    def pv01_by_book(self) -> pd.Series:
        return (self.rates().groupby("book")["pv01_inr"].sum() / LAKH).sort_index()

    def pv01_total(self) -> float:
        return self.rates()["pv01_inr"].sum() / LAKH

    # ---- CS01 (corporate bonds) ----
    def credit(self) -> pd.DataFrame:
        return self.pv01_cf[self.pv01_cf["instrument_type"] == "CORP_BOND"]

    def cs01_total(self) -> float:
        return self.credit()["pv01_inr"].sum() / LAKH

    def cs01_by_rating(self) -> pd.Series:
        return (self.credit().groupby("rating")["pv01_inr"].sum() / LAKH).sort_index()

    def cs01_rating_bucket(self) -> pd.DataFrame:
        t = self.credit().pivot_table(index="rating", columns="bucket", values="pv01_inr",
                                      aggfunc="sum", fill_value=0.0) / LAKH
        return t.reindex(columns=BUCKETS, fill_value=0.0).sort_index()

    def cs01_by_book(self) -> pd.Series:
        return (self.credit().groupby("book")["pv01_inr"].sum() / LAKH).sort_index()

    def cs01_by_issuer(self) -> pd.DataFrame:
        """Issuer, rating, trades, CS01 (lakh/bp), largest first."""
        c = self.credit()
        g = c.groupby(["issuer", "rating"]).agg(cs01=("pv01_inr", "sum"),
                                                trades=("trade_id", lambda s: ", ".join(sorted(set(s)))))
        g["cs01"] /= LAKH
        return g.reset_index().sort_values(["cs01", "issuer"], ascending=[False, True]).reset_index(drop=True)

    def issuer_exposure(self) -> pd.DataFrame:
        """Issuer, rating, net market value (₹ cr), largest first."""
        v = self.valued[self.valued["instrument_type"] == "CORP_BOND"]
        g = v.groupby(["issuer", "rating"])["mv_cr"].sum().reset_index(name="exposure_cr")
        return g.sort_values(["exposure_cr", "issuer"], ascending=[False, True]).reset_index(drop=True)

    # ---- FX and equity ----
    def fx_delta_total(self) -> float:
        return float(self.fx["delta_cr"].sum())

    def equity_delta_by_book(self) -> pd.Series:
        return self.equity.groupby("book")["delta_cr"].sum().sort_index(ascending=False)

    def equity_delta_total(self) -> float:
        return float(self.equity["delta_cr"].sum())

    def equity_gross_cr(self) -> float:
        return float(self.equity["mv_cr"].abs().sum())

    def stock_mv(self) -> pd.DataFrame:
        """Net market value per stock (₹ cr) and share of desk gross, largest |MV| first."""
        g = self.equity.groupby("instrument_id")["mv_cr"].sum().reset_index(name="mv_cr")
        g["share_pct"] = g["mv_cr"].abs() / self.equity_gross_cr() * 100.0
        g["abs"] = g["mv_cr"].abs()
        return g.sort_values(["abs", "instrument_id"], ascending=[False, True]).drop(columns="abs").reset_index(drop=True)


def _fx_table(valued: pd.DataFrame, usd_inr: float) -> pd.DataFrame:
    fx = valued[valued["instrument_type"] == "FX_SPOT"]
    g = fx.groupby("currency")["mv_inr"].sum().reset_index()
    g["mv_usd"] = g["mv_inr"] / usd_inr
    g["delta_cr"] = g["mv_inr"] * 0.01 / CRORE
    return g.sort_values("currency", key=lambda s: s.map({"USD": 0}).fillna(1)).reset_index(drop=True)


def net_open_position_usd_m(fx: pd.DataFrame) -> float:
    """Net each currency first; then NOP = max(sum of net longs, sum of |net shorts|), in USD m."""
    longs = fx.loc[fx["mv_usd"] > 0, "mv_usd"].sum()
    shorts = -fx.loc[fx["mv_usd"] < 0, "mv_usd"].sum()
    return float(max(longs, shorts)) / 1e6


def hedge_flags(pv01_cf: pd.DataFrame) -> pd.DataFrame:
    """'Rate-hedged, credit open': a desk with CS01 >= ₹10 lakh/bp whose net rate
    PV01 (all its bonds: G-secs, T-bills and corporates) is no more than 25% of
    its CS01. Such a desk looks flat on a PV01 report but still loses if spreads widen."""
    rows = []
    for desk in DESKS:
        d = pv01_cf[pv01_cf["desk"] == desk] if len(pv01_cf) else pv01_cf
        cs01 = d.loc[d["instrument_type"] == "CORP_BOND", "pv01_inr"].sum() / LAKH if len(d) else 0.0
        net = d["pv01_inr"].sum() / LAKH if len(d) else 0.0
        flagged = cs01 >= HEDGE_FLAG_MIN_CS01_LAKH and abs(net) <= HEDGE_FLAG_MAX_RATE_SHARE * cs01
        rows.append(dict(desk=desk, cs01=cs01, net_rate_pv01=net, flagged=bool(flagged)))
    return pd.DataFrame(rows)


def convexity_check(book: Book, trade_id: str = "T0007", shift_bp: float = 100.0) -> dict:
    """Compare a full reprice for a large yield rise with the straight-line
    PV01 estimate. For a long bond the real loss is smaller (convexity)."""
    pv01 = full_reprice_pv01_inr(book, trade_id)
    full = bond_value_change_inr(book, trade_id, shift_bp)
    return dict(trade_id=trade_id, shift_bp=shift_bp, pv01_lakh=pv01 / LAKH,
                linear_loss_cr=pv01 * shift_bp / CRORE, full_loss_cr=-full / CRORE)


def compute(book: Book) -> Measures:
    valued = value_positions(book)
    issuer_rating = book.instruments[["issuer", "rating"]]
    valued = valued.join(issuer_rating, on="instrument_id")
    pv01_cf = bond_pv01_by_vertex(book)
    fx = _fx_table(valued, book.fx_spot["USD"])
    eq = valued.loc[valued["instrument_type"] == "EQUITY", ["trade_id", "book", "instrument_id", "mv_cr"]].copy()
    eq["delta_cr"] = eq["mv_cr"] * 0.01
    return Measures(valued=valued, pv01_cf=pv01_cf, fx=fx, equity=eq.reset_index(drop=True),
                    nop_usd_m=net_open_position_usd_m(fx), hedge_flags=hedge_flags(pv01_cf),
                    convexity=convexity_check(book))

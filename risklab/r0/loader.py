"""Load and check the book, the instrument master and all market data.

The loader refuses to continue if anything is wrong. It checks every row and
then stops with one message listing each problem with its line number and
trade_id, so a bad book never produces a number.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pandas as pd

from risklab import ROOT, load_run_config, load_yaml

POSITION_COLUMNS = ["trade_id", "desk", "book", "instrument_type", "instrument_id", "currency",
                    "notional", "quantity", "accounting_category", "trade_date", "source"]
DESKS = ["Rates", "Credit", "FX", "Equity"]
INSTRUMENT_TYPES = {"GSEC", "TBILL", "CORP_BOND", "FX_SPOT", "EQUITY"}
BOND_TYPES = {"GSEC", "TBILL", "CORP_BOND"}
# RBI categories used in this trading book (HFT is a sub-category of FVTPL).
ACCOUNTING_CATEGORIES = {"AFS", "FVTPL_HFT"}
# H.10 series name for each currency (both quoted as units per 1 USD).
H10_SERIES = {"USD": "India", "EUR": "Euro"}


class BookDataError(Exception):
    """Raised when the book or its market data fails a check."""


@dataclass
class Book:
    as_of: date
    seed: int
    positions: pd.DataFrame          # one row per trade, notional/quantity as numbers
    instruments: pd.DataFrame        # indexed by instrument_id
    market_data: dict                # (instrument_id, field) -> value, for the as-of date
    fx_spot: dict                    # currency -> INR per 1 unit (INR -> 1.0)
    fx_snapshot: str                 # relative path of the H.10 snapshot used
    fx_snapshot_sha256: str
    hierarchy: dict = field(repr=False, default_factory=dict)


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise BookDataError(f"File not found: {path}")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _books_from_hierarchy(h: dict) -> dict:
    """book -> (desk, accounting_category)."""
    out = {}
    for desk, d in h["bank"]["treasury"]["desks"].items():
        for book, b in d["books"].items():
            out[book] = (desk, b["accounting_category"])
    return out


def load_fx_spot(snapshot: Path, as_of: date) -> dict:
    """INR value of one unit of USD and EUR on the as-of date, from H.10.

    H.10 (as mirrored) gives units of currency per 1 USD, so:
      USD/INR = INR per USD
      EUR/INR = INR per USD / EUR per USD
    """
    raw = _read_csv(snapshot)
    day = raw[raw["Date"] == as_of.isoformat()]
    rates = {row["Country"]: float(row["Exchange rate"]) for _, row in day.iterrows()
             if row["Exchange rate"] != ""}
    spot = {"INR": 1.0}
    if "India" in rates:
        spot["USD"] = rates["India"]
        if "Euro" in rates:
            spot["EUR"] = rates["India"] / rates["Euro"]
    return spot


def load_book(positions_path: Path | None = None,
              instruments_path: Path | None = None,
              market_data_path: Path | None = None,
              as_of: date | None = None) -> Book:
    cfg = load_run_config()
    as_of = as_of or cfg["as_of_date"]
    positions_path = positions_path or ROOT / "data" / "positions.csv"
    instruments_path = instruments_path or ROOT / "data" / "synthetic" / "instruments.csv"
    market_data_path = market_data_path or ROOT / "data" / "synthetic" / "market_data.csv"

    hierarchy = load_yaml("config/hierarchy.yaml")
    books = _books_from_hierarchy(hierarchy)

    # ---- FX snapshot: must be the exact file named in run.yaml ----
    snap = ROOT / cfg["fx_snapshot"]
    if not snap.exists():
        raise BookDataError(f"FX snapshot not found: {cfg['fx_snapshot']}")
    sha = _sha256(snap)
    if sha != cfg["fx_snapshot_sha256"]:
        raise BookDataError(f"FX snapshot {cfg['fx_snapshot']} has changed: sha256 {sha} "
                            f"does not match config/run.yaml ({cfg['fx_snapshot_sha256']})")
    fx_spot = load_fx_spot(snap, as_of)

    # ---- instruments ----
    inst = _read_csv(instruments_path)
    if inst["instrument_id"].duplicated().any():
        dups = sorted(inst.loc[inst["instrument_id"].duplicated(), "instrument_id"])
        raise BookDataError(f"instruments.csv has duplicate instrument_id: {dups}")
    inst = inst.set_index("instrument_id")

    # ---- market data for the as-of date ----
    md = _read_csv(market_data_path)
    md = md[md["as_of_date"] == as_of.isoformat()]
    bad_src = md[md["source"] != "SYNTHETIC"]
    if len(bad_src):
        raise BookDataError(f"market_data.csv rows must have source SYNTHETIC: {bad_src['instrument_id'].tolist()}")
    market = {(r.instrument_id, r.field): float(r.value) for r in md.itertuples()}

    # ---- positions ----
    pos = _read_csv(positions_path)
    missing_cols = [c for c in POSITION_COLUMNS if c not in pos.columns]
    if missing_cols:
        raise BookDataError(f"positions.csv is missing columns: {missing_cols}")

    errors = []
    seen = set()
    for i, r in pos.iterrows():
        where = f"positions.csv line {i + 2} (trade_id {r['trade_id'] or '<blank>'})"
        if not r["trade_id"]:
            errors.append(f"{where}: trade_id is missing")
        elif r["trade_id"] in seen:
            errors.append(f"{where}: duplicate trade_id")
        seen.add(r["trade_id"])

        if not r["desk"]:
            errors.append(f"{where}: desk is missing")
        elif r["desk"] not in DESKS:
            errors.append(f"{where}: unknown desk {r['desk']!r} (expected one of {DESKS})")

        if r["book"] not in books:
            errors.append(f"{where}: book {r['book']!r} is not in config/hierarchy.yaml")
        else:
            book_desk, book_cat = books[r["book"]]
            if r["desk"] and r["desk"] != book_desk:
                errors.append(f"{where}: book {r['book']} belongs to desk {book_desk}, not {r['desk']}")
            if r["accounting_category"] != book_cat:
                errors.append(f"{where}: accounting_category {r['accounting_category']!r} does not match "
                              f"book {r['book']} ({book_cat})")
        if r["accounting_category"] not in ACCOUNTING_CATEGORIES:
            errors.append(f"{where}: accounting_category must be one of {sorted(ACCOUNTING_CATEGORIES)}, "
                          f"got {r['accounting_category']!r}")

        if r["source"] != "SYNTHETIC":
            errors.append(f"{where}: source must be SYNTHETIC, got {r['source']!r}")

        has_n, has_q = r["notional"] != "", r["quantity"] != ""
        if has_n == has_q:
            errors.append(f"{where}: exactly one of notional or quantity must be filled")
        for col in ("notional", "quantity"):
            if r[col] != "":
                try:
                    float(r[col])
                except ValueError:
                    errors.append(f"{where}: {col} {r[col]!r} is not a number")

        iid, typ = r["instrument_id"], r["instrument_type"]
        if typ not in INSTRUMENT_TYPES:
            errors.append(f"{where}: unknown instrument_type {typ!r}")
            continue
        if iid not in inst.index:
            errors.append(f"{where}: unknown instrument {iid!r} (not in instruments.csv)")
            continue
        if inst.at[iid, "instrument_type"] != typ:
            errors.append(f"{where}: instrument {iid} is {inst.at[iid, 'instrument_type']} in instruments.csv, "
                          f"not {typ}")
        if inst.at[iid, "currency"] != r["currency"]:
            errors.append(f"{where}: currency {r['currency']!r} does not match instrument {iid} "
                          f"({inst.at[iid, 'currency']})")
        if typ == "EQUITY" and not has_q:
            errors.append(f"{where}: equity positions need a quantity")
        if typ != "EQUITY" and not has_n:
            errors.append(f"{where}: {typ} positions need a notional")

        # market data present?
        if typ in BOND_TYPES and (iid, "yield_pct") not in market:
            errors.append(f"{where}: no market data (yield_pct) for {iid} on {as_of}")
        if typ == "EQUITY" and (iid, "price") not in market:
            errors.append(f"{where}: no market data (price) for {iid} on {as_of}")
        if r["currency"] not in fx_spot:
            errors.append(f"{where}: no market data (H.10 FX spot) for {r['currency']} on {as_of}")

    if errors:
        raise BookDataError("Book failed checks; nothing was valued.\n  " + "\n  ".join(errors))

    pos["notional"] = pd.to_numeric(pos["notional"].replace("", None))
    pos["quantity"] = pd.to_numeric(pos["quantity"].replace("", None))
    return Book(as_of=as_of, seed=cfg["seed"], positions=pos, instruments=inst, market_data=market,
                fx_spot=fx_spot, fx_snapshot=cfg["fx_snapshot"], fx_snapshot_sha256=sha, hierarchy=hierarchy)

"""Tests for R0, grouped by the acceptance criteria in tickets/R0.md."""
from __future__ import annotations

import re
import shutil
import socket
import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from risklab import ROOT, load_run_config, load_yaml
from risklab.r0 import generate, loader, report
from risklab.r0.loader import BookDataError, load_book
from risklab.r0.pricing import bond_price, coupon_dates
from risklab.r0.report import mv_by_desk, value_positions

DESKS = ["Rates", "Credit", "FX", "Equity"]
DATA = ROOT / "data"


@pytest.fixture(scope="module")
def book():
    return load_book()


@pytest.fixture(scope="module")
def valued(book):
    return value_positions(book)


@pytest.fixture(scope="module")
def positions():
    return pd.read_csv(DATA / "positions.csv", dtype=str, keep_default_na=False)


@pytest.fixture(scope="module")
def instruments():
    return pd.read_csv(DATA / "synthetic" / "instruments.csv", dtype=str, keep_default_na=False)


def _run_cli(cwd: Path) -> subprocess.CompletedProcess:
    """Run `python -m risklab r0` as a separate process, the way a user would."""
    return subprocess.run([sys.executable, "-m", "risklab", "r0"], cwd=cwd,
                          capture_output=True, text=True, timeout=120)


@pytest.fixture(scope="module")
def fresh_copy(tmp_path_factory) -> Path:
    """A copy of the repo without .git, .venv or caches: stands in for a fresh clone."""
    dest = tmp_path_factory.mktemp("clone") / "risk-lab"
    shutil.copytree(ROOT, dest, ignore=shutil.ignore_patterns(
        ".git", ".venv", "venv", "__pycache__", ".pytest_cache", "private", ".env"))
    return dest


# ---------------------------------------------------------------------------
# AC1: `python -m risklab r0` prints MV in INR crore by desk and in total, with the as-of date
# ---------------------------------------------------------------------------

def test_ac1_cli_prints_desks_total_and_as_of(fresh_copy):
    res = _run_cli(fresh_copy)
    assert res.returncode == 0, res.stderr
    out = res.stdout
    assert "As-of date   : 2026-11-23" in out
    assert "MV (INR cr)" in out

    def amount(label):
        m = re.search(rf"^{label}\s+\d+\s+(-?[\d,]+\.\d\d)$", out, re.MULTILINE)
        assert m, f"no line for {label}"
        return float(m.group(1).replace(",", ""))

    desk_amounts = [amount(d) for d in DESKS]
    # printed desk figures are rounded to 0.01, so their sum can differ from the total by rounding only
    assert amount("Total") == pytest.approx(sum(desk_amounts), abs=0.005 * len(DESKS))


# ---------------------------------------------------------------------------
# AC2: positions.csv shape and required fields
# ---------------------------------------------------------------------------

def test_ac2_positions_file_spec(positions):
    assert 20 <= len(positions) <= 30
    assert set(positions["desk"]) == set(DESKS)
    for col in ["trade_id", "desk", "book", "instrument_type", "instrument_id", "currency",
                "notional", "quantity", "accounting_category", "source"]:
        assert col in positions.columns
    assert positions["trade_id"].is_unique
    assert set(positions["accounting_category"]) <= {"FVTPL_HFT", "AFS"}
    assert (positions["source"] == "SYNTHETIC").all()


def test_ac2_notional_or_quantity(positions):
    has_n = positions["notional"] != ""
    has_q = positions["quantity"] != ""
    assert (has_n ^ has_q).all(), "every row needs exactly one of notional or quantity"
    is_eq = positions["instrument_type"] == "EQUITY"
    assert has_q[is_eq].all() and has_n[~is_eq].all()


def test_sizing_guide(valued):
    """Book stays close to the ticket's sizing guide."""
    v = valued
    rates_long_face_cr = v[(v.desk == "Rates") & (v.notional > 0)].notional.sum() / 1e7
    credit_face_cr = v[v.desk == "Credit"].notional.sum() / 1e7
    assert rates_long_face_cr == pytest.approx(4000, rel=0.05)
    assert credit_face_cr == pytest.approx(1500, rel=0.05)
    assert v[v.currency == "USD"].notional.sum() == 150_000_000
    assert v[v.currency == "EUR"].notional.sum() == 40_000_000
    assert v[v.desk == "Equity"].mv_cr.sum() == pytest.approx(400, rel=0.05)


# ---------------------------------------------------------------------------
# AC3: FX spot from the cached Fed H.10 snapshot; everything else synthetic and labelled; runs offline
# ---------------------------------------------------------------------------

def test_ac3_fx_spot_matches_h10_snapshot(book):
    cfg = load_run_config()
    assert cfg["fx_snapshot"].startswith("data/public/")
    h10 = pd.read_csv(ROOT / cfg["fx_snapshot"])
    day = h10[h10["Date"] == "2026-11-23"].set_index("Country")["Exchange rate"]
    assert book.fx_spot["USD"] == day["India"]                    # INR per USD
    assert book.fx_spot["EUR"] == day["India"] / day["Euro"]      # both quoted per USD


def test_ac3_runs_offline(monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError("R0 tried to use the network")
    monkeypatch.setattr(socket, "socket", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    v = value_positions(load_book())
    assert len(v) > 0


def test_ac3_other_data_labelled_synthetic(instruments):
    md = pd.read_csv(DATA / "synthetic" / "market_data.csv", dtype=str)
    assert (md["source"] == "SYNTHETIC").all()
    assert (instruments["source"] == "SYNTHETIC").all()


def test_ac3_changed_snapshot_is_refused(monkeypatch):
    cfg = dict(load_run_config(), fx_snapshot_sha256="0" * 64)
    monkeypatch.setattr(loader, "load_run_config", lambda: cfg)
    with pytest.raises(BookDataError, match="has changed"):
        load_book()


# ---------------------------------------------------------------------------
# AC4: bonds priced from coupon, maturity and yield (G-secs semi-annual, corporates annual)
# ---------------------------------------------------------------------------

def test_ac4_no_stored_bond_prices(instruments):
    md = pd.read_csv(DATA / "synthetic" / "market_data.csv", dtype=str)
    bonds = set(instruments.loc[instruments.instrument_type.isin(["GSEC", "TBILL", "CORP_BOND"]), "instrument_id"])
    assert set(md.loc[md.instrument_id.isin(bonds), "field"]) == {"yield_pct"}


def test_ac4_coupon_conventions(instruments, book):
    g = instruments[instruments.instrument_type == "GSEC"]
    c = instruments[instruments.instrument_type == "CORP_BOND"]
    assert (g.coupon_freq == "2").all() and (g.day_count == "30E/360").all()
    assert (c.coupon_freq == "1").all() and (c.day_count == "ACT/365").all()
    # schedule really is 6-monthly for a G-sec and 12-monthly for a corporate
    _, gs = coupon_dates(date(2028, 6, 15), 2, book.as_of)
    assert gs == [date(2026, 12, 15), date(2027, 6, 15), date(2027, 12, 15), date(2028, 6, 15)]
    _, cb = coupon_dates(date(2029, 3, 20), 1, book.as_of)
    assert cb == [date(2027, 3, 20), date(2028, 3, 20), date(2029, 3, 20)]


def test_ac4_price_moves_when_yield_is_bumped(book):
    """R1 will bump yields to get PV01: every bond's price must fall when its yield rises 1 bp."""
    for iid, inst in book.instruments[book.instruments.instrument_type.isin(["GSEC", "CORP_BOND"])].iterrows():
        y = book.market_data[(iid, "yield_pct")]
        args = (float(inst.coupon_pct), date.fromisoformat(inst.maturity_date),
                int(inst.coupon_freq), inst.day_count)
        base = bond_price(*args, y, book.as_of).full
        bumped = bond_price(*args, y + 0.01, book.as_of).full
        assert bumped < base, iid


def test_ac4_par_when_yield_equals_coupon():
    """On a coupon date, a bond yielding its own coupon is worth exactly 100."""
    gsec = bond_price(7.0, date(2030, 6, 15), 2, "30E/360", 7.0, date(2025, 6, 15))
    assert gsec.full == pytest.approx(100.0, abs=1e-9) and gsec.accrued == 0
    corp = bond_price(8.0, date(2027, 6, 1), 1, "ACT/365", 8.0, date(2024, 6, 1))   # no 29-Feb inside
    assert corp.full == pytest.approx(100.0, abs=1e-9)


# ---------------------------------------------------------------------------
# AC5: missing desk, unknown instrument or no market data stops with a message naming the row
# ---------------------------------------------------------------------------

def _broken_copy(tmp_path: Path, trade_id: str, **changes) -> Path:
    pos = pd.read_csv(DATA / "positions.csv", dtype=str, keep_default_na=False)
    for col, val in changes.items():
        pos.loc[pos.trade_id == trade_id, col] = val
    out = tmp_path / "positions.csv"
    pos.to_csv(out, index=False)
    return out


def test_ac5_missing_desk_names_row(tmp_path):
    with pytest.raises(BookDataError, match=r"line 6 \(trade_id T0005\): desk is missing"):
        load_book(positions_path=_broken_copy(tmp_path, "T0005", desk=""))


def test_ac5_unknown_desk_names_row(tmp_path):
    with pytest.raises(BookDataError, match=r"line 18 \(trade_id T0017\): unknown desk 'Commodities'"):
        load_book(positions_path=_broken_copy(tmp_path, "T0017", desk="Commodities"))


def test_ac5_unknown_instrument_names_row(tmp_path):
    with pytest.raises(BookDataError, match=r"line 13 \(trade_id T0012\): unknown instrument 'CB_NOPE_2030'"):
        load_book(positions_path=_broken_copy(tmp_path, "T0012", instrument_id="CB_NOPE_2030"))


def test_ac5_no_market_data_names_row(tmp_path):
    md = pd.read_csv(DATA / "synthetic" / "market_data.csv", dtype=str)
    md_path = tmp_path / "market_data.csv"
    md[md.instrument_id != "GS_2046_730"].to_csv(md_path, index=False)
    with pytest.raises(BookDataError, match=r"line 7 \(trade_id T0006\): no market data \(yield_pct\) for GS_2046_730"):
        load_book(market_data_path=md_path)


def test_ac5_no_fx_for_other_date():
    with pytest.raises(BookDataError, match=r"no market data .* on 2026-11-22"):
        load_book(as_of=date(2026, 11, 22))   # a Sunday: no H.10 rate, no synthetic data


def test_ac5_cli_stops_with_error(tmp_path, monkeypatch, capsys):
    bad = _broken_copy(tmp_path, "T0005", desk="")
    monkeypatch.setattr(report, "load_book", lambda: load_book(positions_path=bad))
    assert report.main([]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""                       # no numbers printed for a bad book
    assert "trade_id T0005" in captured.err


# ---------------------------------------------------------------------------
# AC6: hierarchy and risk appetite config files
# ---------------------------------------------------------------------------

def test_ac6_hierarchy(positions):
    h = load_yaml("config/hierarchy.yaml")
    desks = h["bank"]["treasury"]["desks"]
    assert h["bank"]["name"] and h["bank"]["treasury"]["name"] == "Treasury"
    assert set(desks) == set(DESKS)
    books = {b for d in desks.values() for b in d["books"]}
    assert set(positions["book"]) <= books


def test_ac6_risk_appetite():
    ra = load_yaml("config/risk_appetite.yaml")
    assert ra["appetite_statement"]
    assert {"tier_1", "tier_2", "tier_3"} == set(ra["tiers"])
    for tier in ra["tiers"].values():
        assert tier["limits"]
        assert all(lim["owner"] and "value" in lim for lim in tier["limits"])


# ---------------------------------------------------------------------------
# AC7: total equals sum of desks; one hand-priced bond ties to 0.01 crore
# ---------------------------------------------------------------------------

def test_ac7_total_equals_sum_of_desks(valued):
    by_desk = mv_by_desk(valued)
    assert list(by_desk.index) == DESKS
    assert by_desk["mv_cr"].sum() == pytest.approx(valued["mv_cr"].sum(), abs=1e-9)
    assert by_desk["positions"].sum() == len(valued)


def test_ac7_hand_priced_gsec_ties(valued):
    """T0001: GS_2028_675, 6.75% semi-annual G-sec maturing 15-Jun-2028,
    face INR 570 crore, yield 6.5293%, settle 23-Nov-2026.

    Worked by hand (see risklab/r0/README.md):
      previous coupon 15-Jun-2026; next 15-Dec-2026.
      30E/360 days settle -> next coupon = 22, so first period fraction = 22/180.
      Each coupon = 6.75 / 2 = 3.375 per 100; discount factor per period 1 + 0.065293/2.
    """
    md = pd.read_csv(DATA / "synthetic" / "market_data.csv")
    assert md.loc[md.instrument_id == "GS_2028_675", "value"].item() == 6.5293

    per_period = 1 + 0.065293 / 2
    cash_flows = [(3.375, 22 / 180), (3.375, 1 + 22 / 180), (3.375, 2 + 22 / 180), (103.375, 3 + 22 / 180)]
    full = sum(c / per_period ** n for c, n in cash_flows)
    accrued = 6.75 * 158 / 360            # 15-Jun to 23-Nov is 158 days on 30E/360
    hand_mv_cr = full / 100 * 570

    row = valued.set_index("trade_id").loc["T0001"]
    assert row.accrued == pytest.approx(accrued, abs=1e-9)
    assert hand_mv_cr == pytest.approx(588.69, abs=0.01)          # the number written in the README
    assert row.mv_cr == pytest.approx(hand_mv_cr, abs=0.01)


# ---------------------------------------------------------------------------
# AC8: same as-of date -> identical output; header shows as-of date, seed and snapshot
# ---------------------------------------------------------------------------

def test_ac8_generator_reproduces_committed_files(tmp_path):
    cfg = load_run_config()
    generate.write(tmp_path, cfg["seed"], cfg["as_of_date"])
    for rel in ["positions.csv", "synthetic/instruments.csv", "synthetic/market_data.csv"]:
        assert (tmp_path / rel).read_bytes() == (DATA / rel).read_bytes(), rel


def test_ac8_identical_output_across_runs_and_copies(fresh_copy):
    here, there, again = _run_cli(ROOT), _run_cli(fresh_copy), _run_cli(fresh_copy)
    assert here.returncode == there.returncode == again.returncode == 0
    assert here.stdout == there.stdout == again.stdout


def test_ac8_header(capsys):
    assert report.main([]) == 0
    out = capsys.readouterr().out
    cfg = load_run_config()
    assert f"As-of date   : {cfg['as_of_date'].isoformat()}" in out
    assert f"Seed         : {cfg['seed']}" in out
    assert cfg["fx_snapshot"] in out
    assert cfg["fx_snapshot_sha256"][:12] in out

"""Tests for R0: book checks, pricing tie-out and reproducibility."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from risklab import ROOT, load_run_config, load_yaml
from risklab.r0 import generate
from risklab.r0.loader import BookDataError, load_book
from risklab.r0.report import main as r0_main, mv_by_desk, value_positions


@pytest.fixture(scope="module")
def valued():
    return value_positions(load_book())


# ---------- AC7: totals ----------

def test_total_equals_sum_of_desks(valued):
    by_desk = mv_by_desk(valued)
    assert list(by_desk.index) == ["Rates", "Credit", "FX", "Equity"]
    assert by_desk["mv_cr"].sum() == pytest.approx(valued["mv_cr"].sum(), abs=1e-9)
    assert by_desk["positions"].sum() == len(valued)


# ---------- AC7: one hand-priced bond ties to 0.01 crore ----------

def test_hand_priced_gsec_ties(valued):
    """T0001: GS_2028_675, 6.75% semi-annual G-sec maturing 15-Jun-2028,
    face INR 570 crore, yield 6.5293%, settle 23-Nov-2026.

    Worked by hand (see risklab/r0/README.md):
      previous coupon 15-Jun-2026; next 15-Dec-2026.
      30E/360 days settle -> next coupon = 22, so first period fraction = 22/180.
      Each coupon = 6.75 / 2 = 3.375 per 100; discount factor per period 1 + 0.065293/2.
    """
    md = pd.read_csv(ROOT / "data" / "synthetic" / "market_data.csv")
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


# ---------- AC2: shape of the book ----------

def test_positions_file_spec():
    pos = pd.read_csv(ROOT / "data" / "positions.csv", dtype=str, keep_default_na=False)
    assert 20 <= len(pos) <= 30
    assert set(pos["desk"]) == {"Rates", "Credit", "FX", "Equity"}
    assert set(pos["accounting_category"]) <= {"HFT", "AFS"}
    assert (pos["source"] == "SYNTHETIC").all()
    for col in ["trade_id", "desk", "book", "instrument_type", "instrument_id", "currency",
                "notional", "quantity", "accounting_category", "source"]:
        assert col in pos.columns


# ---------- AC5: clear errors naming the row ----------

def _broken_copy(tmp_path: Path, trade_id: str, **changes) -> Path:
    pos = pd.read_csv(ROOT / "data" / "positions.csv", dtype=str, keep_default_na=False)
    for col, val in changes.items():
        pos.loc[pos.trade_id == trade_id, col] = val
    out = tmp_path / "positions.csv"
    pos.to_csv(out, index=False)
    return out


def test_missing_desk_names_row(tmp_path):
    with pytest.raises(BookDataError, match=r"line 6 \(trade_id T0005\): desk is missing"):
        load_book(positions_path=_broken_copy(tmp_path, "T0005", desk=""))


def test_unknown_instrument_names_row(tmp_path):
    with pytest.raises(BookDataError, match=r"line 13 \(trade_id T0012\): unknown instrument 'CB_NOPE_2030'"):
        load_book(positions_path=_broken_copy(tmp_path, "T0012", instrument_id="CB_NOPE_2030"))


def test_no_market_data_names_row(tmp_path):
    md = pd.read_csv(ROOT / "data" / "synthetic" / "market_data.csv", dtype=str)
    md = md[md.instrument_id != "GS_2046_730"]
    md_path = tmp_path / "market_data.csv"
    md.to_csv(md_path, index=False)
    with pytest.raises(BookDataError, match=r"line 7 \(trade_id T0006\): no market data \(yield_pct\) for GS_2046_730"):
        load_book(market_data_path=md_path)


def test_no_fx_for_other_date():
    from datetime import date
    with pytest.raises(BookDataError, match=r"no market data .* on 2026-11-22"):
        load_book(as_of=date(2026, 11, 22))   # a Sunday: no H.10 rate, no synthetic data


# ---------- AC8: reproducible ----------

def test_generator_reproduces_committed_files(tmp_path):
    cfg = load_run_config()
    generate.write(tmp_path, cfg["seed"], cfg["as_of_date"])
    for rel in ["positions.csv", "synthetic/instruments.csv", "synthetic/market_data.csv"]:
        assert (tmp_path / rel).read_bytes() == (ROOT / "data" / rel).read_bytes(), rel


def test_output_identical_and_header(capsys):
    assert r0_main([]) == 0
    first = capsys.readouterr().out
    assert r0_main([]) == 0
    assert capsys.readouterr().out == first
    cfg = load_run_config()
    assert f"As-of date   : {cfg['as_of_date'].isoformat()}" in first
    assert f"Seed         : {cfg['seed']}" in first
    assert cfg["fx_snapshot"] in first


# ---------- AC6: config files ----------

def test_config_files_exist():
    h = load_yaml("config/hierarchy.yaml")
    assert set(h["bank"]["treasury"]["desks"]) == {"Rates", "Credit", "FX", "Equity"}
    ra = load_yaml("config/risk_appetite.yaml")
    assert {"tier_1", "tier_2", "tier_3"} <= set(ra["tiers"])
    for tier in ra["tiers"].values():
        assert all("owner" in lim for lim in tier["limits"])

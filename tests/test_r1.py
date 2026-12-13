"""Tests for R1, grouped by the acceptance criteria in tickets/R1.md.

Expected figures are the ticket's, to 2 decimals in the ticket's units.
"""
from __future__ import annotations

import re
import subprocess
import sys
from datetime import date

import pandas as pd
import pytest
import yaml

from risklab import ROOT, load_yaml
from risklab.r0.loader import load_book
from risklab.r1 import fingerprint as fp_mod
from risklab.r1.measures import (BUCKETS, CRORE, LAKH, VERTICES, compute, full_reprice_pv01_inr,
                                 hedge_flags, bond_pv01_by_vertex, vertex_weights)
from risklab.r1.breach_log import COLUMNS as BREACH_COLUMNS
from risklab.r1.breach_log import write_breach_log
from risklab.r1.limits import REQUIRED_FIELDS, LimitsConfigError, evaluate, load_limits, status_for
from risklab.r1.report import main as r1_main
from risklab.r1.report import render

TOL_LAKH = 0.01
TOL_CR = 0.01


@pytest.fixture(scope="module")
def book():
    return load_book()


@pytest.fixture(scope="module")
def m(book):
    return compute(book)


def _run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "risklab", *args], cwd=ROOT,
                          capture_output=True, text=True, timeout=120)


# ---------------------------------------------------------------- AC1 fingerprint

class TestAC1Fingerprint:
    def test_header_has_commit_python_and_libraries(self, book, m):
        text = render(book, m)
        fp = fp_mod.fingerprint()
        assert re.search(r"Code\s+: git ([0-9a-f]{12}(-dirty)?|unknown)", text)
        assert f"Python       : {fp['python']}" in text
        for lib in ("numpy", "pandas", "scipy"):
            assert f"{lib} {fp[lib]}" in text

    def test_header_has_r0_lines(self, book, m):
        text = render(book, m)
        assert "As-of date   : 2026-11-23" in text
        assert "Seed         : 2026" in text
        assert f"sha256 {book.fx_snapshot_sha256[:12]}" in text

    def test_dirty_suffix_follows_git_status(self):
        status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                                capture_output=True, text=True).stdout.strip()
        assert fp_mod.git_commit().endswith("-dirty") == bool(status)


# ---------------------------------------------------------------- AC2 rates PV01

class TestAC2RatesPV01:
    def test_total(self, m):
        assert m.pv01_total() == pytest.approx(200.82, abs=0.005)

    @pytest.mark.parametrize("bucket,expected", [("0-1Y", 10.25), ("1-5Y", 60.86),
                                                 ("5-10Y", 55.84), ("10Y+", 73.88)])
    def test_buckets(self, m, bucket, expected):
        assert m.pv01_by_bucket()[bucket] == pytest.approx(expected, abs=0.005)

    @pytest.mark.parametrize("bk,expected", [("RATES_GSEC_AFS", 104.14), ("RATES_GSEC_HFT", 92.11),
                                             ("RATES_TBILL_HFT", 4.57)])
    def test_books(self, m, bk, expected):
        assert m.pv01_by_book()[bk] == pytest.approx(expected, abs=0.005)

    def test_ten_vertices_four_buckets(self, m):
        assert list(m.pv01_by_vertex().index) == VERTICES
        assert list(m.pv01_by_bucket().index) == BUCKETS

    def test_cli_prints_total(self):
        res = _run_cli("r1")
        assert res.returncode == 0, res.stderr
        assert re.search(r"Rates desk PV01.*Total\s+200\.82", res.stdout)


# ---------------------------------------------------------------- AC3 cross-checks

class TestAC3CrossChecks:
    def test_buckets_add_to_total(self, m):
        assert m.pv01_by_bucket().sum() == pytest.approx(m.pv01_total(), abs=TOL_LAKH)

    def test_cash_flows_add_to_full_reprice_every_trade(self, book, m):
        by_trade = m.pv01_cf.groupby("trade_id")["pv01_inr"].sum()
        assert len(by_trade) == 16      # 10 rates + 6 credit bonds
        for trade_id, cf_sum in by_trade.items():
            full = full_reprice_pv01_inr(book, trade_id)
            assert abs(cf_sum - full) / LAKH <= TOL_LAKH, trade_id

    @pytest.mark.parametrize("years,expected", [
        (0.25, {"3M": 1.0}), (1.0, {"1Y": 1.0}), (10.0, {"10Y": 1.0}), (30.0, {"30Y": 1.0}),
        (1.5, {"1Y": 0.5, "2Y": 0.5}), (12.5, {"10Y": 0.5, "15Y": 0.5}),
        (0.1, {"3M": 1.0}), (32.0, {"30Y": 1.0}),
    ])
    def test_vertex_weights(self, years, expected):
        got = vertex_weights(years)
        assert got.keys() == expected.keys()
        for k, w in expected.items():
            assert got[k] == pytest.approx(w)

    def test_short_t0010_negative_in_every_bucket(self, m):
        t = m.pv01_cf[m.pv01_cf["trade_id"] == "T0010"].groupby("bucket")["pv01_inr"].sum()
        assert len(t) > 0
        assert (t < 0).all(), t.to_dict()


# ---------------------------------------------------------------- AC4 CS01

class TestAC4CS01:
    def test_total(self, m):
        assert m.cs01_total() == pytest.approx(54.00, abs=0.005)

    @pytest.mark.parametrize("rating,expected", [("AA", 34.69), ("AAA", 19.31)])
    def test_by_rating(self, m, rating, expected):
        assert m.cs01_by_rating()[rating] == pytest.approx(expected, abs=0.005)

    def test_rating_bucket_table_adds_up(self, m):
        rb = m.cs01_rating_bucket()
        assert list(rb.columns) == BUCKETS
        pd.testing.assert_series_equal(rb.sum(axis=1), m.cs01_by_rating(), check_names=False, atol=1e-9)

    @pytest.mark.parametrize("bk,expected", [("CREDIT_CORP_HFT", 31.16), ("CREDIT_CORP_AFS", 22.84)])
    def test_by_book(self, m, bk, expected):
        assert m.cs01_by_book()[bk] == pytest.approx(expected, abs=0.005)

    def test_largest_issuer(self, m):
        top = m.cs01_by_issuer().iloc[0]
        assert top.issuer.startswith("Infra Corp F")
        assert top.trades == "T0016"
        assert top.cs01 == pytest.approx(21.75, abs=0.005)
        assert m.cs01_by_issuer()["cs01"].is_monotonic_decreasing


# ---------------------------------------------------------------- AC5 hedge flag

class TestAC5HedgeFlag:
    def test_no_desk_flagged_today(self, m):
        assert not m.hedge_flags["flagged"].any()

    def test_gsec_short_on_credit_desk_raises_flag(self, book, tmp_path):
        # Size a short in the 2033 G-sec so it offsets the Credit desk's rate PV01.
        credit_pv01 = compute(book).cs01_total() * LAKH
        pv01_per_rupee_face = full_reprice_pv01_inr(book, "T0003") / book.positions.set_index("trade_id").at["T0003", "notional"]
        hedge_face = -round(credit_pv01 / pv01_per_rupee_face / 1e7) * 1e7   # whole crore
        pos = pd.read_csv(ROOT / "data" / "positions.csv", dtype=str, keep_default_na=False)
        extra = dict(trade_id="T9001", desk="Credit", book="CREDIT_CORP_HFT", instrument_type="GSEC",
                     instrument_id="GS_2033_718", currency="INR", notional=str(int(hedge_face)), quantity="",
                     accounting_category="FVTPL_HFT", trade_date="2026-11-20", source="SYNTHETIC")
        path = tmp_path / "positions.csv"
        pd.concat([pos, pd.DataFrame([extra])]).to_csv(path, index=False)

        hedged = load_book(positions_path=path)
        flags = hedge_flags(bond_pv01_by_vertex(hedged)).set_index("desk")
        credit = flags.loc["Credit"]
        assert abs(credit.net_rate_pv01) < 1.0           # about zero
        assert credit.cs01 == pytest.approx(54.00, abs=0.005)
        assert bool(credit.flagged)
        assert not flags.drop("Credit")["flagged"].any()


# ---------------------------------------------------------------- AC6 FX

class TestAC6FX:
    @pytest.mark.parametrize("ccy,expected", [("USD", 13.94), ("EUR", 4.05)])
    def test_delta_by_currency(self, m, ccy, expected):
        assert m.fx.set_index("currency").at[ccy, "delta_cr"] == pytest.approx(expected, abs=0.005)

    def test_delta_total(self, m):
        assert m.fx_delta_total() == pytest.approx(17.99, abs=0.005)

    def test_eur_inr_is_h10_cross(self, book):
        assert book.fx_spot["EUR"] > book.fx_spot["USD"]       # EUR worth more rupees than USD
        assert book.fx_spot["EUR"] == pytest.approx(101.2202, abs=1e-4)

    def test_net_open_position(self, m):
        assert m.nop_usd_m == pytest.approx(193.58, abs=0.005)


# ---------------------------------------------------------------- AC7 equity

class TestAC7Equity:
    @pytest.mark.parametrize("bk,expected", [("EQ_CASH_HFT", 2.95), ("EQ_CASH_AFS", 1.10)])
    def test_delta_by_book(self, m, bk, expected):
        assert m.equity_delta_by_book()[bk] == pytest.approx(expected, abs=0.005)

    def test_delta_total(self, m):
        assert m.equity_delta_total() == pytest.approx(4.05, abs=0.005)

    def test_gross(self, m):
        assert m.equity_gross_cr() == pytest.approx(405.00, abs=0.005)

    def test_largest_stock(self, m):
        top = m.stock_mv().iloc[0]
        assert top.instrument_id == "EQ_BANK_01"
        assert top.mv_cr == pytest.approx(105.00, abs=0.005)
        assert round(top.share_pct, 1) == 25.9


# ---------------------------------------------------------------- AC8 linear vs curved

class TestAC8Linearity:
    def test_fx_full_reval_plus_5pct(self, book, m):
        for r in m.valued[m.valued["instrument_type"] == "FX_SPOT"].itertuples():
            bumped = r.notional * book.fx_spot[r.currency] * 1.05
            pnl_cr = (bumped - r.mv_inr) / CRORE
            delta_cr = r.mv_inr * 0.01 / CRORE
            assert abs(pnl_cr - 5 * delta_cr) <= TOL_CR, r.trade_id

    def test_equity_full_reval_plus_5pct(self, book, m):
        for r in m.valued[m.valued["instrument_type"] == "EQUITY"].itertuples():
            bumped = r.quantity * r.unit_price * 1.05
            pnl_cr = (bumped - r.mv_inr) / CRORE
            delta_cr = r.mv_cr * 0.01
            assert abs(pnl_cr - 5 * delta_cr) <= TOL_CR, r.trade_id

    def test_t0007_convexity(self, m):
        c = m.convexity
        assert c["trade_id"] == "T0007"
        assert 0 < c["full_loss_cr"] < c["linear_loss_cr"]

    def test_report_says_which_are_linear(self, book, m):
        text = render(book, m)
        assert "Linear (exact for any size of move)" in text
        assert "Curved (good for small moves only): PV01 and CS01" in text


# ---------------------------------------------------------------- AC9 limits.yaml

# id -> (limit value, today, usage % rounded, status) from the ticket's limits table
TICKET_LIMITS = {
    "L2-RATES": (250, 200.82, 80, "green"), "L2-CREDIT": (70, 54.00, 77, "green"),
    "L2-FX": (250, 193.58, 77, "green"), "L2-EQ": (500, 405.00, 81, "green"),
    "L3-R-B1": (20, 10.25, 51, "green"), "L3-R-B2": (75, 60.86, 81, "green"),
    "L3-R-B3": (70, 55.84, 80, "green"), "L3-R-B4": (90, 73.88, 82, "green"),
    "L3-R-AFS": (130, 104.14, 80, "green"), "L3-R-HFT": (120, 92.11, 77, "green"),
    "L3-R-TB": (10, 4.57, 46, "green"), "L3-C-AA": (45, 34.69, 77, "green"),
    "L3-C-AAA": (30, 19.31, 64, "green"), "L3-C-HFT": (40, 31.16, 78, "green"),
    "L3-C-AFS": (30, 22.84, 76, "green"), "L3-C-ISS": (15, 21.75, 145, "red"),
    "L3-C-EXP-AA": (400, 352.56, 88, "amber"), "L3-C-EXP-AAA": (500, 389.01, 78, "green"),
    "L3-FX-USD": (18, 13.94, 77, "green"), "L3-FX-EUR": (6, 4.05, 67, "green"),
    "L3-EQ-HFT": (4, 2.95, 74, "green"), "L3-EQ-AFS": (1.5, 1.10, 73, "green"),
    "L3-EQ-1": (125, 105.00, 84, "green"),
}


@pytest.fixture(scope="module")
def results(m):
    return evaluate(m, load_limits())


def _write_limits(tmp_path, mutate):
    doc = yaml.safe_load((ROOT / "config" / "limits.yaml").read_text())
    mutate(doc["limits"])
    p = tmp_path / "limits.yaml"
    p.write_text(yaml.safe_dump(doc))
    return p


class TestAC9LimitsYaml:
    def test_every_row_has_all_fields(self):
        raw = yaml.safe_load((ROOT / "config" / "limits.yaml").read_text())["limits"]
        for row in raw:
            assert set(REQUIRED_FIELDS) <= set(row), row

    def test_values_match_ticket_table(self):
        limits = {lim.id: lim for lim in load_limits()}
        assert set(limits) == set(TICKET_LIMITS)
        for lid, (value, *_rest) in TICKET_LIMITS.items():
            assert limits[lid].value == value, lid
        assert {limits[i].tier for i in limits if i.startswith("L2")} == {2}
        assert {limits[i].approved_by for i in limits if i.startswith("L3")} == {"CRO"}

    def test_missing_field_stops_naming_row(self, tmp_path):
        p = _write_limits(tmp_path, lambda rows: rows[2].pop("owner"))
        with pytest.raises(LimitsConfigError, match=r"row 3 \(L2-FX\): missing field\(s\) owner"):
            load_limits(p)

    def test_unknown_measure_stops_naming_row(self, tmp_path):
        p = _write_limits(tmp_path, lambda rows: rows[0].update(measure="dv01"))
        with pytest.raises(LimitsConfigError, match=r"row 1 \(L2-RATES\): unknown measure 'dv01'"):
            load_limits(p)

    @pytest.mark.parametrize("bad", [0, -5])
    def test_value_not_above_zero_stops_naming_row(self, tmp_path, bad):
        p = _write_limits(tmp_path, lambda rows: rows[4].update(value=bad))
        with pytest.raises(LimitsConfigError, match=r"row 5 \(L3-R-B1\): value must be above zero"):
            load_limits(p)

    def test_unit_mismatch_stops(self, tmp_path):
        p = _write_limits(tmp_path, lambda rows: rows[0].update(unit="INR crore per bp"))
        with pytest.raises(LimitsConfigError, match=r"L2-RATES.*does not match measure pv01"):
            load_limits(p)

    def test_all_bad_rows_listed_together(self, tmp_path):
        def two_bad(rows):
            rows[0].update(value=0)
            rows[1].pop("approved_by")
        p = _write_limits(tmp_path, two_bad)
        with pytest.raises(LimitsConfigError) as e:
            load_limits(p)
        assert "L2-RATES" in str(e.value) and "L2-CREDIT" in str(e.value)

    def test_cli_stops_on_bad_limits(self, tmp_path, monkeypatch, capsys):
        p = _write_limits(tmp_path, lambda rows: rows[0].update(value=-1))
        import risklab.r1.report as rep
        monkeypatch.setattr(rep, "load_limits", lambda: load_limits(p))
        assert rep.main(breach_log_path=tmp_path / "log.csv") == 1
        err = capsys.readouterr()
        assert "L2-RATES" in err.err and err.out == ""
        assert not (tmp_path / "log.csv").exists()

    def test_risk_appetite_points_to_limits_yaml(self):
        ra = load_yaml("config/risk_appetite.yaml")["tiers"]
        assert any(lim["value"] == "TBD" for lim in ra["tier_1"]["limits"])
        for tier in ("tier_2", "tier_3"):
            assert ra[tier]["limits_file"] == "config/limits.yaml"
            for lim in ra[tier]["limits"]:
                assert lim["value"] != "TBD"
                assert "limits.yaml" in lim["value"] or "until R2" in lim["value"]


# ---------------------------------------------------------------- AC10 RAG report

class TestAC10RAG:
    @pytest.mark.parametrize("u,expected", [(84.99, "green"), (85.0, "amber"), (100.0, "amber"),
                                            (100.01, "red")])
    def test_thresholds(self, u, expected):
        assert status_for(u) == expected

    def test_matches_ticket_table(self, results):
        for r in results:
            limit, today, use, status = TICKET_LIMITS[r.limit.id]
            assert abs(r.value) == pytest.approx(today, abs=0.005), r.limit.id
            assert round(r.usage_pct) == use, r.limit.id
            assert r.status == status, r.limit.id

    def test_one_red_one_amber(self, results):
        reds = [r for r in results if r.status == "red"]
        ambers = [r for r in results if r.status == "amber"]
        assert [(r.limit.id, r.item) for r in reds] == [("L3-C-ISS", "Infra Corp F")]
        assert [(r.limit.id, r.item) for r in ambers] == [("L3-C-EXP-AA", "Infra Corp F")]
        assert round(reds[0].usage_pct) == 145 and round(ambers[0].usage_pct) == 88

    def test_reds_then_ambers_then_greens(self, results):
        order = [r.status for r in results]
        assert order == sorted(order, key={"red": 0, "amber": 1, "green": 2}.get)

    def test_each_limits_list_every_issuer_or_stock(self, results):
        by_id = {r.limit.id: r for r in results}
        assert len(by_id["L3-C-ISS"].detail) == 6
        assert len(by_id["L3-C-EXP-AA"].detail) == 3
        assert len(by_id["L3-C-EXP-AAA"].detail) == 3
        assert len(by_id["L3-EQ-1"].detail) == 6
        assert by_id["L3-EQ-1"].item == "EQ_BANK_01"
        assert by_id["L3-C-EXP-AAA"].item == "PSU Financier A"

    def test_report_row_has_all_columns(self, book, m, results):
        text = render(book, m, results)
        row = next(line for line in text.splitlines() if line.startswith("L3-C-ISS "))
        assert re.search(r"Each issuer: Infra Corp F\s+CS01\s+INR lakh per bp\s+21\.75\s+15\.00\s+145\.0\s+RED", row)


# ---------------------------------------------------------------- AC11 breach log

class TestAC11BreachLog:
    def test_rows_and_columns(self, book, results, tmp_path):
        p = tmp_path / "breach_log.csv"
        write_breach_log(book.as_of, results, p)
        log = pd.read_csv(p, dtype=str)
        assert list(log.columns) == BREACH_COLUMNS
        assert list(log["limit_id"]) == ["L3-C-ISS", "L3-C-EXP-AA"]
        red, amber = log.iloc[0], log.iloc[1]
        assert red.status == "red" and red.usage_pct == "145.0" and red.scope == "Each issuer: Infra Corp F"
        assert red.action_required.startswith("red: reduce or request a temporary increase")
        assert amber.status == "amber" and amber.action_required == "amber: monitor"
        assert set(log["as_of"]) == {"2026-11-23"}

    def test_rerun_same_date_replaces_rows(self, book, results, tmp_path):
        p = tmp_path / "breach_log.csv"
        write_breach_log(book.as_of, results, p)
        first = p.read_text()
        write_breach_log(book.as_of, results, p)
        assert p.read_text() == first
        assert len(pd.read_csv(p)) == 2

    def test_other_dates_are_kept(self, book, results, tmp_path):
        p = tmp_path / "breach_log.csv"
        write_breach_log(date(2026, 11, 20), results, p)
        write_breach_log(book.as_of, results, p)
        write_breach_log(book.as_of, results, p)
        log = pd.read_csv(p, dtype=str)
        assert log.groupby("as_of").size().to_dict() == {"2026-11-20": 2, "2026-11-23": 2}

    def test_all_green_clears_that_date(self, book, results, tmp_path):
        p = tmp_path / "breach_log.csv"
        write_breach_log(book.as_of, results, p)
        greens = [r for r in results if r.status == "green"]
        write_breach_log(book.as_of, greens, p)
        assert len(pd.read_csv(p)) == 0

    def test_main_writes_log(self, tmp_path, capsys):
        p = tmp_path / "breach_log.csv"
        assert r1_main(breach_log_path=p) == 0
        out = capsys.readouterr().out
        assert "1 red, 1 amber, 21 green" in out
        assert len(pd.read_csv(p)) == 2


# ---------------------------------------------------------------- AC12 nothing else moves

class TestAC12Stable:
    def test_r0_total_unchanged(self):
        res = _run_cli("r0")
        assert res.returncode == 0, res.stderr
        assert re.search(r"Total\s+25\s+7,672\.52", res.stdout)

    def test_r1_twice_gives_identical_output(self, tmp_path, capsys):
        p = tmp_path / "breach_log.csv"
        assert r1_main(breach_log_path=p) == 0
        first_out, first_log = capsys.readouterr().out, p.read_text()
        assert r1_main(breach_log_path=p) == 0
        assert capsys.readouterr().out == first_out
        assert p.read_text() == first_log

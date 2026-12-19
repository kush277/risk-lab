"""Tests for R2, grouped by the acceptance criteria in tickets/R2.md.

Known answers are the ticket's. Never change one to make a test pass.
"""
from __future__ import annotations

import hashlib
import math
import re
import subprocess
import sys
from datetime import date

import numpy as np
import pandas as pd
import pytest
import yaml

from risklab import ROOT, load_yaml
from risklab.r0.loader import load_book
from risklab.r1 import fingerprint as fp_mod

NORMAL = ROOT / "data" / "synthetic" / "rf_history_normal.csv"
STRESS = ROOT / "data" / "synthetic" / "rf_history_stress.csv"
TOL_ADD = 0.0001    # ₹ cr, the ticket's add-up tolerance


def _run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "risklab", *args], cwd=ROOT,
                          capture_output=True, text=True, encoding="utf-8", timeout=300)


@pytest.fixture(scope="module")
def book():
    return load_book()


@pytest.fixture(scope="module")
def cli_report():
    """The report exactly as a user sees it."""
    res = _run_cli("r2")
    assert res.returncode == 0, res.stderr
    return res.stdout


# ---------------------------------------------------------------- AC1 fingerprint and reproducibility

class TestAC1Reproducible:
    def test_header_has_fingerprint_settings_and_hashes(self, cli_report):
        fp = fp_mod.fingerprint()
        assert "As-of date   : 2026-11-23" in cli_report
        assert "Seed         : 2026" in cli_report
        assert "Fed H.10, sha256 f546721d1f1d" in cli_report
        assert re.search(r"Code\s+: git ([0-9a-f]{12}(-dirty)?|unknown)", cli_report)
        assert f"Python       : {fp['python']}" in cli_report
        for lib in ("numpy", "pandas", "scipy"):
            assert f"{lib} {fp[lib]}" in cli_report
        for path in (NORMAL, STRESS):
            assert hashlib.sha256(path.read_bytes()).hexdigest() in cli_report
        assert "Student-t, 5 degrees of freedom" in cli_report
        assert "Student-t, 4 degrees of freedom" in cli_report

    def test_r2_twice_gives_identical_output(self, cli_report):
        assert _run_cli("r2").stdout == cli_report

    def test_regenerating_gives_byte_identical_files(self, tmp_path):
        from risklab.r2.generate import write
        write(tmp_path)
        assert (tmp_path / NORMAL.name).read_bytes() == NORMAL.read_bytes()
        assert (tmp_path / STRESS.name).read_bytes() == STRESS.read_bytes()

    def test_config_matches_ticket(self):
        f = {x["name"]: x for x in load_yaml("config/var.yaml")["factors"]}
        assert len(f) == 20
        assert [x["vol"] for x in f.values()] == [3, 3, 3, 3.5, 3.5, 3.5, 4, 3.5, 3.5, 3.5, 1.5, 2.5,
                                                  0.34, 0.40, 1.6, 1.4, 1.0, 1.6, 1.2, 1.5]
        assert all(x["source"] == "SYNTHETIC" for x in f.values())
        assert {n for n, x in f.items() if x["lh_days"] == 40} == {"SPREAD_AAA", "SPREAD_AA"}
        assert {x["lh_days"] for n, x in f.items() if not n.startswith("SPREAD")} == {10}

    def test_sample_volatility_is_exactly_the_stated_one(self):
        vols = np.array([x["vol"] for x in load_yaml("config/var.yaml")["factors"]])
        normal = pd.read_csv(NORMAL).iloc[:, 1:].to_numpy()
        stress = pd.read_csv(STRESS, skiprows=1).iloc[:, 1:].to_numpy()
        assert normal.std(axis=0, ddof=1) == pytest.approx(vols, abs=1e-5)
        assert stress.std(axis=0, ddof=1) == pytest.approx(3 * vols, abs=1e-5)

    def test_correlations_match_ticket(self):
        from risklab.r2.generate import correlation_matrix
        cfg = load_yaml("config/var.yaml")
        names = [x["name"] for x in cfg["factors"]]
        for kind, stressed in (("normal", False), ("stress", True)):
            c = pd.DataFrame(correlation_matrix(cfg, kind), names, names)
            within = (lambda r: (1 + r) / 2) if stressed else (lambda r: r)
            k = 1.5 if stressed else 1.0
            assert c.at["GSEC_2Y", "GSEC_10Y"] == pytest.approx(within(0.4 + 0.6 * math.exp(-0.08 * 8)))
            assert c.at["SPREAD_AAA", "SPREAD_AA"] == pytest.approx(within(0.7))
            assert c.at["FX_USD", "FX_EUR"] == pytest.approx(within(0.5))
            assert c.at["EQ_BANK_01", "EQ_IT_01"] == pytest.approx(within(0.45))
            for a, b, r in (("GSEC_5Y", "SPREAD_AA", .2), ("GSEC_5Y", "FX_USD", .3), ("GSEC_5Y", "EQ_IT_01", -.2),
                            ("SPREAD_AA", "FX_EUR", .2), ("SPREAD_AA", "EQ_IT_01", -.3), ("FX_USD", "EQ_IT_01", -.3)):
                assert c.at[a, b] == c.at[b, a] == pytest.approx(k * r)
            assert (np.diag(c) == 1).all()

    def test_stops_if_correlation_matrix_is_not_positive_definite(self, tmp_path):
        from risklab.r2.generate import CorrelationError, write
        cfg = load_yaml("config/var.yaml")
        cfg["correlations"]["cross"] = [["gsec", "spread", 0.9], ["gsec", "fx", 0.9], ["spread", "fx", -0.9]]
        with pytest.raises(CorrelationError, match="not positive definite"):
            write(tmp_path, cfg)
        assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------- AC2 history loader

@pytest.fixture(scope="module")
def normal(book):
    from risklab.r2.history import load_history
    return load_history("normal", book.as_of)


@pytest.fixture(scope="module")
def stress(book):
    from risklab.r2.history import load_history
    return load_history("stress", book.as_of)


class TestAC2HistoryLoader:
    def _broken(self, tmp_path, book, edit, kind="normal"):
        """Apply `edit` to the file's lines, load it and return the error message."""
        from risklab.r2.history import HistoryError, load_history
        src = NORMAL if kind == "normal" else STRESS
        lines = src.read_text(encoding="utf-8").splitlines()
        edit(lines)
        p = tmp_path / src.name
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with pytest.raises(HistoryError) as e:
            load_history(kind, book.as_of, p)
        assert src.name in str(e.value)
        return str(e.value)

    def test_both_files_250_rows_20_factors(self, normal, stress):
        for h in (normal, stress):
            assert h.shape == (250, 20)
            assert np.isfinite(h.to_numpy()).all()
        assert normal.index[0] == "2025-12-09" and normal.index[-1] == "2026-11-23"
        assert all(date.fromisoformat(d).weekday() < 5 for d in normal.index)
        assert stress.index[0] == "STRESS-001" and stress.index[-1] == "STRESS-250"
        assert STRESS.read_text().splitlines()[0] == "SYNTHETIC STRESS YEAR: not a real period"

    def test_missing_row_stops(self, tmp_path, book):
        msg = self._broken(tmp_path, book, lambda ls: ls.pop(10))
        assert "249 rows" in msg and "expected 2025-12-22" in msg

    def test_duplicate_row_stops(self, tmp_path, book):
        assert "STRESS-003" in self._broken(tmp_path, book, lambda ls: ls.insert(5, ls[4]), "stress")

    def test_blank_cell_stops_naming_row_and_factor(self, tmp_path, book):
        def blank(ls):
            cells = ls[7].split(",")
            cells[14] = ""
            ls[7] = ",".join(cells)
        msg = self._broken(tmp_path, book, blank)
        assert "line 8 (2025-12-17)" in msg and "FX_EUR" in msg

    def test_text_cell_stops(self, tmp_path, book):
        def text(ls):
            ls[4] = ls[4].rsplit(",", 1)[0] + ",oops"
        msg = self._broken(tmp_path, book, text, "stress")
        assert "line 5 (STRESS-003)" in msg and "EQ_ENERGY_01" in msg

    def test_missing_factor_stops(self, tmp_path, book):
        def drop_last(ls):
            ls[:] = [x.rsplit(",", 1)[0] for x in ls]
        assert "EQ_ENERGY_01" in self._broken(tmp_path, book, drop_last)

    def test_stress_file_without_its_label_stops(self, tmp_path, book):
        assert "SYNTHETIC STRESS YEAR" in self._broken(tmp_path, book, lambda ls: ls.pop(0), "stress")

    def test_missing_file_stops(self, tmp_path, book):
        from risklab.r2.history import HistoryError, load_history
        with pytest.raises(HistoryError, match="not found"):
            load_history("normal", book.as_of, tmp_path / "nope.csv")

    def test_every_position_maps_to_a_factor(self, book):
        from risklab.r2.history import position_factors
        pf = position_factors(book)
        assert list(pf) == list(book.positions["trade_id"])
        assert all(pf.values())
        assert pf["T0017"] == {"FX_USD": 1.0} and pf["T0020"] == {"EQ_BANK_01": 1.0}
        assert pf["T0008"] == {"GSEC_3M": 1.0}                      # 66 days: before 3M, all on 3M
        assert set(pf["T0007"]) == {"GSEC_20Y", "GSEC_30Y"}         # 30Y G-sec, 29.9 years
        assert set(pf["T0016"]) == {"GSEC_5Y", "GSEC_10Y", "SPREAD_AA"}
        for tid, w in pf.items():                                   # curve weights add up to 1
            curve = [v for k, v in w.items() if k.startswith("GSEC")]
            assert not curve or sum(curve) == pytest.approx(1.0)

    def test_unmapped_position_stops_naming_trade_and_factor(self, book):
        from risklab.r2.history import HistoryError, position_factors
        names = [f["name"] for f in load_yaml("config/var.yaml")["factors"] if f["name"] != "EQ_IT_01"]
        with pytest.raises(HistoryError, match="T0021.*EQ_IT_01"):
            position_factors(book, names)

    def test_cli_stops_before_printing(self, monkeypatch, capsys):
        import risklab.r2.report as rep
        from risklab.r2.history import HistoryError

        def bad(*a, **k):
            raise HistoryError("rf_history_normal.csv line 8: gap")
        monkeypatch.setattr(rep, "load_history", bad)
        assert rep.main([]) == 1
        out = capsys.readouterr()
        assert out.out == "" and "line 8" in out.err


# ---------------------------------------------------------------- AC3 full-revaluation P&L

@pytest.fixture(scope="module")
def pnl(book, normal):
    from risklab.r2.engine import scenario_pnl
    return scenario_pnl(book, normal)


@pytest.fixture(scope="module")
def stress_pnl(book, stress):
    from risklab.r2.engine import scenario_pnl
    return scenario_pnl(book, stress)


@pytest.fixture(scope="module")
def exposures(book):
    from risklab.r2.engine import position_exposures
    return position_exposures(book)


class TestAC3FullRevaluation:
    def test_every_position_every_day(self, book, pnl, stress_pnl):
        for p in (pnl, stress_pnl):
            assert p.shape == (250, 25)
            assert list(p.columns) == list(book.positions["trade_id"])
            assert np.isfinite(p.to_numpy()).all()

    def test_positions_add_up_to_book_desk_and_treasury(self, book, normal, stress, pnl, stress_pnl):
        """Separate route: value the shocked book as a whole, total it by book, desk and
        Treasury, and subtract today's totals. Must match the sum of position P&Ls every day."""
        from risklab.r0.report import value_positions
        from risklab.r2.engine import by_book, by_desk, shocked_book
        from risklab.r2.history import position_factors
        factors = position_factors(book)
        today = value_positions(book)
        assert today["mv_cr"].sum() == pytest.approx(7672.52, abs=0.005)
        for hist, p in ((normal, pnl), (stress, stress_pnl)):
            books, desks = by_book(book, p), by_desk(book, p)
            assert list(desks.columns) == ["Rates", "Credit", "FX", "Equity", "Treasury"]
            for day, moves in hist.iterrows():
                then = value_positions(shocked_book(book, moves, factors))
                for level, mine in (("book", books), ("desk", desks)):
                    diff = then.groupby(level)["mv_cr"].sum() - today.groupby(level)["mv_cr"].sum()
                    assert (mine.loc[day, diff.index] - diff).abs().max() < TOL_ADD, (day, level)
                assert abs(desks.at[day, "Treasury"] - (then["mv_cr"].sum() - today["mv_cr"].sum())) < TOL_ADD, day

    def test_scenario_value_by_hand_for_one_corporate_bond(self, book, normal, pnl):
        """T0016 on the first day: move its yield by the interpolated curve change plus the AA spread change."""
        from risklab.r0.pricing import bond_price
        d, inst = normal.iloc[0], book.instruments.loc["CB_CORP_2036_790"]
        mat = date(2036, 5, 12)
        w10 = ((mat - book.as_of).days / 365 - 5) / 5
        move_bp = (1 - w10) * d["GSEC_5Y"] + w10 * d["GSEC_10Y"] + d["SPREAD_AA"]

        def price(y):
            return bond_price(float(inst.coupon_pct), mat, 1, "ACT/365", y, book.as_of).full
        hand = (price(8.4297 + move_bp / 100) - price(8.4297)) / 100 * 350      # 350 cr face
        assert pnl["T0016"].iloc[0] == pytest.approx(hand, abs=1e-9)

    def test_fx_and_equity_are_linear_in_r1_delta(self, book, normal, stress, pnl, stress_pnl):
        from risklab.r1.measures import compute
        valued = compute(book).valued.set_index("trade_id")
        linear = valued[valued["instrument_type"].isin(["FX_SPOT", "EQUITY"])]
        assert len(linear) == 9
        for hist, p in ((normal, pnl), (stress, stress_pnl)):
            for tid, r in linear.iterrows():
                factor = f"FX_{r.currency}" if r.instrument_type == "FX_SPOT" else r.instrument_id
                delta_cr_per_pct = r.mv_cr * 0.01
                assert (p[tid] - delta_cr_per_pct * hist[factor]).abs().max() < TOL_ADD, tid

    def test_t0007_convexity_on_biggest_stress_yield_rise(self, book, stress, stress_pnl):
        from risklab.r1.measures import full_reprice_pv01_inr
        from risklab.r2.history import position_factors
        w = position_factors(book)["T0007"]
        move_bp = sum(x * stress[f] for f, x in w.items())
        day = move_bp.idxmax()
        assert move_bp[day] > 0
        full_loss = -stress_pnl.at[day, "T0007"]
        shortcut_loss = full_reprice_pv01_inr(book, "T0007") * move_bp[day] / 1e7
        assert 0 < full_loss < shortcut_loss

    def test_biggest_gap_to_pv01_shortcut(self, book, normal, pnl, exposures, cli_report):
        from risklab.r2.engine import by_desk, pv01_shortcut_gap
        g = pv01_shortcut_gap(book, normal, pnl, exposures)
        full = by_desk(book, pnl)["Rates"]
        rates = [t for t in book.positions.loc[book.positions.desk == "Rates", "trade_id"]]
        shortcut = (normal @ exposures.loc[rates].sum())
        gap = full - shortcut
        assert g["day"] == gap.abs().idxmax()
        assert g["gap_cr"] == pytest.approx(gap[g["day"]])
        assert g["gap_pct"] == pytest.approx(abs(gap[g["day"]] / full[g["day"]]) * 100)
        assert re.search(rf"Biggest gap.*{g['day']}", cli_report)
        assert f"{g['gap_cr']:.4f}" in cli_report and f"{g['gap_pct']:.2f}%" in cli_report

    def test_bond_exposures_are_r1_pv01(self, book, exposures):
        """Curve exposures add up to R1's PV01 for each desk (Rates 200.82, Credit 54.00 lakh per bp)."""
        curve = exposures.filter(like="GSEC").sum(axis=1) * -100          # cr per bp -> lakh per bp, gain if yields fall
        spread = exposures.filter(like="SPREAD").sum(axis=1) * -100
        desk = book.positions.set_index("trade_id")["desk"]
        assert curve[desk == "Rates"].sum() == pytest.approx(200.82, abs=0.005)
        assert curve[desk == "Credit"].sum() == pytest.approx(54.00, abs=0.005)
        assert spread[desk == "Credit"].sum() == pytest.approx(54.00, abs=0.005)
        assert spread[desk == "Rates"].sum() == 0


# ---------------------------------------------------------------- AC4 VaR by the ranked-day rule

@pytest.fixture(scope="module")
def ticket_fixture():
    """250 days whose 7 worst losses are the ticket's; every other day loses less than 10.1. Shuffled."""
    worst = [-16.2, -14.1, -13.9, -12.0, -11.3, -10.8, -10.1]
    rest = np.linspace(-10.0, 15.0, 243)
    days = np.concatenate([worst, rest])
    return pd.Series(np.random.default_rng(1).permutation(days))


class TestAC4RankedDayVaR:
    @pytest.mark.parametrize("confidence,rank", [(0.95, 13), (0.975, 7), (0.99, 3)])
    def test_rank_on_250_days(self, confidence, rank):
        from risklab.r2.engine import var_rank
        assert var_rank(250, confidence) == rank

    def test_rank_is_not_thrown_off_by_float_rounding(self):
        from risklab.r2.engine import var_rank
        assert var_rank(20_000, 0.95) == 1000      # 20000 x (1 - 0.95) is 1000.0000000000009 in floats
        assert var_rank(20_000, 0.99) == 200

    def test_known_answers(self, ticket_fixture):
        from risklab.r2.engine import hs_var
        assert hs_var(ticket_fixture, 0.99) == pytest.approx(13.90, abs=1e-9)
        assert hs_var(ticket_fixture, 0.975) == pytest.approx(10.10, abs=1e-9)

    def test_tied_days_count_separately(self, ticket_fixture):
        from risklab.r2.engine import hs_var
        tied = ticket_fixture.replace(-14.1, -16.2)      # two days at 16.2, so 13.9 is still 3rd
        assert hs_var(tied, 0.99) == pytest.approx(13.90)

    def test_report_shows_var_as_a_positive_loss(self, book, pnl, cli_report):
        from risklab.r2.engine import by_desk
        assert "loss, INR crore" in cli_report
        for unit, p in by_desk(book, pnl).items():
            v = [-np.sort(p.to_numpy())[k - 1] for k in (13, 7, 3)]
            row = rf"(?m)^{unit}\s+" + r"\s+".join(re.escape(f"{x:.2f}") for x in v)
            assert re.search(row, cli_report), unit


# ---------------------------------------------------------------- AC5 Expected Shortfall

class TestAC5ExpectedShortfall:
    def test_known_answer(self, ticket_fixture):
        from risklab.r2.engine import hs_es
        assert hs_es(ticket_fixture) == pytest.approx(13.05, abs=1e-9)

    def test_es_at_least_var_on_every_desk_and_treasury(self, book, pnl, stress_pnl):
        from risklab.r2.engine import by_desk, hs_es, hs_var
        for p in (pnl, stress_pnl):
            for unit, series in by_desk(book, p).items():
                assert hs_es(series) >= hs_var(series, 0.975), unit

    def test_flat_tail_gives_es_equal_to_var(self):
        from risklab.r2.engine import hs_es, hs_var
        flat = pd.Series([-10.1] * 7 + list(np.linspace(-10.0, 15.0, 243)))
        assert hs_es(flat) == hs_var(flat, 0.975) == 10.1

    def test_report_prints_es(self, book, pnl, cli_report):
        from risklab.r2.engine import by_desk
        assert "ES 97.5%" in cli_report
        for unit, p in by_desk(book, pnl).items():
            es = -np.sort(p.to_numpy())[:6].mean()
            assert re.search(rf"(?m)^{unit}(\s+[\d.]+){{3}}\s+{re.escape(f'{es:.2f}')}$", cli_report), unit


# ---------------------------------------------------------------- AC6 diversification

def _desks_frame(**cols):
    d = pd.DataFrame(cols)
    d["Treasury"] = d.sum(axis=1)
    return d


class TestAC6Diversification:
    def test_report_prints_sum_treasury_and_benefit(self, book, pnl, cli_report):
        from risklab.r2.engine import by_desk, hs_var
        v = {u: hs_var(p, 0.99) for u, p in by_desk(book, pnl).items()}
        total = v["Rates"] + v["Credit"] + v["FX"] + v["Equity"]
        benefit = total - v["Treasury"]
        row = rf"VaR 99%\s+{total:.2f}\s+{v['Treasury']:.2f}\s+{benefit:.2f}\s+{benefit / total * 100:.1f}%"
        assert re.search(row, cli_report)

    def test_treasury_es_at_most_sum_of_desk_es(self, book, pnl, stress_pnl):
        from risklab.r2.engine import by_desk, hs_es
        for p in (pnl, stress_pnl):
            es = {u: hs_es(s) for u, s in by_desk(book, p).items()}
            assert es["Treasury"] <= es["Rates"] + es["Credit"] + es["FX"] + es["Equity"] + 1e-9

    def test_flag_when_treasury_var_exceeds_sum_of_desks(self):
        """Each desk has 2 separate disaster days, which 99% VaR (3rd worst) ignores on
        each desk alone, but the Treasury has 8 of them."""
        from risklab.r2.engine import diversification
        from risklab.r2.report import render_diversification
        cols = {}
        for i, desk in enumerate(("Rates", "Credit", "FX", "Equity")):
            p = np.full(250, -1.0)
            p[[2 * i, 2 * i + 1]] = -50.0
            cols[desk] = p
        d = diversification(_desks_frame(**cols))
        assert d["VaR 99%"]["treasury"] == 53.0 and d["VaR 99%"]["sum_of_desks"] == 4.0
        assert "FLAG: Treasury VaR is above the sum of the desk VaRs" in "\n".join(render_diversification(d))

    def test_no_flag_when_desks_offset(self):
        from risklab.r2.engine import diversification
        from risklab.r2.report import render_diversification
        x = np.linspace(-10, 10, 250)
        d = diversification(_desks_frame(Rates=x, Credit=-x, FX=x * 0.5, Equity=x * 0.0))
        assert "FLAG" not in "\n".join(render_diversification(d))


# ---------------------------------------------------------------- AC7 parametric cross-check

class TestAC7Parametric:
    USD, EUR = 13.94, 4.05                 # ₹ cr per 1%, stated in the ticket

    def _var(self, usd, eur, rho=0.5, **kw):
        from risklab.r2.engine import parametric_var
        cov = np.array([[0.34 ** 2, rho * 0.34 * 0.40], [rho * 0.34 * 0.40, 0.40 ** 2]])
        return parametric_var(np.array([usd, eur]), cov, **kw)

    def test_z_is_exact(self):
        from risklab.r2.engine import z_score
        assert z_score(0.95) == pytest.approx(1.6449, abs=5e-5)
        assert z_score(0.99) == pytest.approx(2.3263, abs=5e-5)

    @pytest.mark.parametrize("kw,usd,eur,desk", [
        ({"confidence": 0.99}, 11.03, 3.77, 13.32),
        ({"z": 2.33}, 11.04, 3.77, 13.34),          # textbook z; 13.34 corrected by the PO on 19 Dec
    ])
    def test_known_answers(self, kw, usd, eur, desk):
        assert round(self._var(self.USD, 0, **kw), 2) == usd
        assert round(self._var(0, self.EUR, **kw), 2) == eur
        assert round(self._var(self.USD, self.EUR, **kw), 2) == desk

    def test_perfect_correlation_adds_up(self):
        whole = self._var(self.USD, self.EUR, rho=1.0, confidence=0.99)
        parts = self._var(self.USD, 0, confidence=0.99) + self._var(0, self.EUR, confidence=0.99)
        assert whole == pytest.approx(parts)

    def test_short_position_is_a_sign_flip(self):
        short = self._var(self.USD, -self.EUR, rho=0.5, confidence=0.99)
        assert short == pytest.approx(self._var(self.USD, self.EUR, rho=-0.5, confidence=0.99))
        assert short < self._var(self.USD, 0, confidence=0.99)          # the short EUR is a partial hedge

    def test_mapping_is_by_maturity_not_by_cash_flow(self, book, exposures):
        """T0007's coupons must not show up on the short vertices, as they do in R1."""
        assert set(exposures.columns[exposures.loc["T0007"] != 0]) == {"GSEC_20Y", "GSEC_30Y"}
        t16 = exposures.loc["T0016"]
        assert t16["SPREAD_AA"] == pytest.approx(t16.filter(like="GSEC").sum())

    def _long_fixture(self, degrees_of_freedom):
        from risklab.r2.generate import cholesky, correlation_matrix, draw
        cfg = load_yaml("config/var.yaml")
        vols = np.array([f["vol"] for f in cfg["factors"]])
        chol = cholesky(correlation_matrix(cfg, "normal"), "normal")
        return draw(np.random.default_rng(2026), chol, vols, 20_000, degrees_of_freedom)

    def test_agrees_with_hs_on_bell_curve_data(self, book, exposures):
        from risklab.r2.engine import desk_exposures, hs_var, parametric_var
        x = self._long_fixture(None)
        for unit, e in desk_exposures(book, exposures).iterrows():
            hs, par = hs_var(pd.Series(x @ e.to_numpy()), 0.95), parametric_var(e, np.cov(x.T), confidence=0.95)
            assert abs(hs / par - 1) < 0.03, unit

    def test_hs_99_is_higher_on_fat_tailed_data(self, book, exposures):
        from risklab.r2.engine import desk_exposures, hs_var, parametric_var
        x = self._long_fixture(5)
        for unit, e in desk_exposures(book, exposures).iterrows():
            assert hs_var(pd.Series(x @ e.to_numpy()), 0.99) > parametric_var(e, np.cov(x.T), confidence=0.99), unit

    def test_report_prints_hs_vs_parametric(self, book, normal, pnl, exposures, cli_report):
        from risklab.r2.engine import by_desk, desk_exposures, hs_var, parametric_var
        section = cli_report.split("3. Cross-check")[1].split("4. ")[0]
        e = desk_exposures(book, exposures)
        for unit, p in by_desk(book, pnl).items():
            cells = []
            for c in (0.95, 0.99):
                hs, par = hs_var(p, c), parametric_var(e.loc[unit], normal.cov(), confidence=c)
                cells += [f"{hs:.2f}", f"{par:.2f}", f"{(hs / par - 1) * 100:+.1f}%"]
            assert re.search(rf"(?m)^{unit}\s+" + r"\s+".join(map(re.escape, cells)), section), unit


# ---------------------------------------------------------------- AC8 Stressed VaR

@pytest.fixture(scope="module")
def result(book, normal, stress):
    from risklab.r2.engine import compute
    return compute(book, normal, stress)


class TestAC8StressedVaR:
    def test_same_file_gives_svar_equal_to_var(self, book, normal):
        from risklab.r2.engine import compute
        r = compute(book, normal, normal)
        for unit in r.desks:
            assert r.svar_99[unit] == r.var_99[unit], unit

    def test_svar_is_the_3rd_worst_stress_day(self, book, result, stress_pnl):
        from risklab.r2.engine import by_desk
        r = result
        for unit, p in by_desk(book, stress_pnl).items():
            assert r.svar_99[unit] == -np.sort(p.to_numpy())[2], unit

    def test_report_prints_svar_and_ratio(self, result, cli_report):
        r = result
        section = cli_report.split("4. Stressed VaR")[1].split("5. ")[0]
        for unit in r.desks:
            v, sv = r.var_99[unit], r.svar_99[unit]
            assert re.search(rf"(?m)^{unit}\s+{v:.2f}\s+{sv:.2f}\s+{sv / v:.2f}x", section), unit


# ---------------------------------------------------------------- AC9 10-day estimates

class TestAC9TenDay:
    def test_known_answer(self):
        from risklab.r2.engine import ten_day
        assert round(ten_day(13.90), 2) == 43.96

    def test_report_labels_and_numbers(self, result, cli_report):
        r = result
        section = cli_report.split("5. 10-day")[1].split("6. ")[0]
        assert "10-day VaR 99%: estimate (√10 scaling)" in section
        assert "10-day SVaR 99%: estimate (√10 scaling)" in section
        for unit in r.desks:
            v, sv = r.var_99[unit] * math.sqrt(10), r.svar_99[unit] * math.sqrt(10)
            assert re.search(rf"(?m)^{unit}\s+{v:.2f}\s+{sv:.2f}$", section), unit


# ---------------------------------------------------------------- AC10 tail days

class TestAC10TailDays:
    def test_three_worst_treasury_days(self, book, pnl):
        from risklab.r2.engine import by_desk, hs_var, tail_days
        desks = by_desk(book, pnl)
        t = tail_days(desks)
        assert list(t.index) == list(desks["Treasury"].sort_values().index[:3])
        assert -t["Treasury"].iloc[2] == hs_var(desks["Treasury"], 0.99)      # the 3rd worst day is the VaR day
        assert (t[["Rates", "Credit", "FX", "Equity"]].sum(axis=1) - t["Treasury"]).abs().max() < TOL_ADD

    def test_report_lists_date_treasury_and_each_desk(self, book, pnl, cli_report):
        from risklab.r2.engine import by_desk
        worst = by_desk(book, pnl).sort_values("Treasury").head(3)
        section = cli_report.split("6. Treasury tail days")[1].split("7. ")[0]
        for day, r in worst.iterrows():
            cells = [r["Treasury"], r["Rates"], r["Credit"], r["FX"], r["Equity"]]
            assert re.search(rf"(?m)^{day}\s+" + r"\s+".join(re.escape(f"{v:.2f}") for v in cells) + "$", section)


# ---------------------------------------------------------------- AC11 VaR limits

# id -> (tier, scope, limit, owner, approved by), from the ticket's limits table
TICKET_VAR_LIMITS = {
    "L1-VAR": (1, {"firm": "Treasury"}, 40, "CRO", "Board"),
    "L2-VAR-RATES": (2, {"desk": "Rates"}, 24.0, "Head of Rates", "ALCO"),
    "L2-VAR-FX": (2, {"desk": "FX"}, 15.0, "Head of FX", "ALCO"),
    "L2-VAR-EQ": (2, {"desk": "Equity"}, 12.0, "Head of Equity", "ALCO"),
    "L2-VAR-CREDIT": (2, {"desk": "Credit"}, 9.0, "Head of Credit Trading", "ALCO"),
}


def _limits_file(tmp_path, mutate):
    doc = load_yaml("config/limits.yaml")
    mutate({r["id"]: r for r in doc["limits"]}, doc["limits"])
    p = tmp_path / "limits.yaml"
    p.write_text(yaml.safe_dump(doc))
    return p


class TestAC11VarLimits:
    def test_limits_match_ticket_table(self):
        from risklab.r1.limits import load_var_limits
        got = {x.id: (x.tier, x.scope, x.value, x.owner, x.approved_by) for x in load_var_limits()}
        assert got == TICKET_VAR_LIMITS
        assert {(x.measure, x.unit) for x in load_var_limits()} == {("var_99_1d", "INR crore")}

    def test_limits_follow_from_appetite_and_plan(self):
        ra = load_yaml("config/risk_appetite.yaml")
        assert ra["tier_1_capital"] == {"value": 16000, "unit": "INR crore", "source": "SYNTHETIC"}
        assert ra["var_appetite"]["max_pct_of_tier_1"] == 0.25
        assert 0.25 / 100 * 16000 == 40
        for lid, share in (("RATES", .40), ("FX", .25), ("EQ", .20), ("CREDIT", .15)):
            assert TICKET_VAR_LIMITS[f"L2-VAR-{lid}"][2] == pytest.approx(share * 1.5 * 40)
        assert sum(v[2] for k, v in TICKET_VAR_LIMITS.items() if k != "L1-VAR") == 60

    def test_risk_appetite_rows(self):
        tiers = load_yaml("config/risk_appetite.yaml")["tiers"]
        firm = [x for x in tiers["tier_1"]["limits"] if "var" in x["measure"]]
        assert len(firm) == 1 and firm[0]["value"] == 40 and firm[0]["measure"] == "var_99_1d"
        assert not any(x["scope"] == "Treasury" for x in tiers["tier_2"]["limits"])

    def test_desk_limits_above_150_pct_stop_naming_rows(self, tmp_path):
        from risklab.r1.limits import LimitsConfigError, load_var_limits
        ok = _limits_file(tmp_path, lambda by_id, rows: None)
        assert len(load_var_limits(ok)) == 5                              # exactly 60 is allowed
        bad = _limits_file(tmp_path, lambda by_id, rows: by_id["L2-VAR-FX"].update(value=15.5))
        with pytest.raises(LimitsConfigError, match=r"60\.5.*150%.*60") as e:
            load_var_limits(bad)
        for lid in TICKET_VAR_LIMITS:
            assert lid in str(e.value)

    @pytest.mark.parametrize("lid", ["L1-VAR", "L2-VAR-EQ"])
    def test_missing_var_row_stops(self, tmp_path, lid):
        from risklab.r1.limits import LimitsConfigError, load_var_limits
        p = _limits_file(tmp_path, lambda by_id, rows: rows.remove(by_id[lid]))
        with pytest.raises(LimitsConfigError, match="Treasury" if lid == "L1-VAR" else "Equity"):
            load_var_limits(p)

    def test_firm_limit_must_match_appetite(self, tmp_path):
        from risklab.r1.limits import LimitsConfigError, load_var_limits
        p = _limits_file(tmp_path, lambda by_id, rows: by_id["L1-VAR"].update(value=45))
        with pytest.raises(LimitsConfigError, match="L1-VAR.*45.*0.25%.*16,000.*40"):
            load_var_limits(p)

    def test_r1_still_sees_only_its_23_limits(self):
        from risklab.r1.limits import load_limits
        assert len(load_limits()) == 23
        assert not any("VAR" in x.id for x in load_limits())


# ---------------------------------------------------------------- AC12 RAG and breach log

FIRM_NOTE = "Firm limit hit with no desk in breach: ALCO decides which desk cuts"


def _score(**var):
    """VaR limits scored on made-up VaR numbers (green unless given)."""
    from risklab.r1.limits import load_var_limits
    from risklab.r2.limits import evaluate_var
    base = {"Rates": 1.0, "Credit": 1.0, "FX": 1.0, "Equity": 1.0, "Treasury": 1.0}
    return evaluate_var({**base, **var}, load_var_limits())


class TestAC12RagAndBreachLog:
    @pytest.mark.parametrize("fx_var,status", [(12.74, "green"), (12.75, "amber"), (15.0, "amber"), (15.0001, "red")])
    def test_bands_from_unrounded_usage(self, fx_var, status):
        assert {r.limit.id: r.status for r in _score(FX=fx_var)}["L2-VAR-FX"] == status

    def test_reds_first_and_usage(self):
        res = _score(FX=16.0, Treasury=36.0)
        assert [(r.limit.id, r.status) for r in res[:2]] == [("L2-VAR-FX", "red"), ("L1-VAR", "amber")]
        assert res[0].usage_pct == pytest.approx(16 / 15 * 100)

    def test_firm_note_only_when_no_desk_is_hit(self):
        from risklab.r2.report import render_limits
        for treasury in (36.0, 41.0):                                          # amber, red
            assert FIRM_NOTE in "\n".join(render_limits(_score(Treasury=treasury)))
            assert FIRM_NOTE not in "\n".join(render_limits(_score(Treasury=treasury, FX=13.0)))
        assert FIRM_NOTE not in "\n".join(render_limits(_score()))

    def test_report_has_a_row_per_limit(self, result, cli_report):
        section = cli_report.split("8. VaR limits")[1]
        for lid, (_, scope, limit, *_rest) in TICKET_VAR_LIMITS.items():
            v = result.var_99[scope.get("desk", "Treasury")]
            use = v / limit * 100
            status = "RED" if use > 100 else "AMBER" if use >= 85 else "GREEN"
            assert re.search(rf"(?m)^{lid}\s.*1-day 99% VaR\s+INR crore\s+{v:.2f}\s+{limit:.2f}\s+{use:.1f}\s+{status}$",
                             section), lid

    def test_each_module_replaces_only_its_own_rows(self, book, tmp_path, capsys):
        """R1, then R2, then each again: the other module's rows must survive every time."""
        from risklab.r1.breach_log import write_breach_log
        from risklab.r1.report import main as r1_main
        p = tmp_path / "breach_log.csv"
        r1_ids = ["L3-C-ISS", "L3-C-EXP-AA"]

        def ids():
            return sorted(pd.read_csv(p)["limit_id"])
        assert r1_main(breach_log_path=p) == 0
        r1_only = p.read_text()
        write_breach_log(book.as_of, _score(FX=16.0, Treasury=36.0), p, module="r2")
        assert ids() == sorted(r1_ids + ["L2-VAR-FX", "L1-VAR"])
        both = p.read_text()
        assert set(r1_only.splitlines()) <= set(both.splitlines())             # R1's rows are untouched
        assert r1_main(breach_log_path=p) == 0
        assert p.read_text() == both                                           # an R1 rerun changes nothing
        write_breach_log(book.as_of, _score(FX=16.0), p, module="r2")          # the firm is green now
        assert ids() == sorted(r1_ids + ["L2-VAR-FX"])
        write_breach_log(book.as_of, _score(), p, module="r2")                 # R2 all green
        assert p.read_text() == r1_only
        capsys.readouterr()

    def test_other_dates_are_kept(self, book, tmp_path):
        from risklab.r1.breach_log import write_breach_log
        p = tmp_path / "breach_log.csv"
        write_breach_log(date(2026, 11, 20), _score(FX=16.0), p, module="r2")
        write_breach_log(book.as_of, _score(FX=16.0), p, module="r2")
        assert pd.read_csv(p).groupby("as_of").size().to_dict() == {"2026-11-20": 1, "2026-11-23": 1}

    def test_cli_logs_ambers_and_reds_with_r1_action_text(self, result, cli_report):
        from risklab.r1.limits import ACTIONS
        log = pd.read_csv(ROOT / "output" / "breach_log.csv")
        log = log[(log["as_of"] == "2026-11-23") & (log["measure"] == "var_99_1d")].set_index("limit_id")
        want = {}
        for lid, (_, scope, limit, *_rest) in TICKET_VAR_LIMITS.items():
            use = result.var_99[scope.get("desk", "Treasury")] / limit * 100
            if use >= 85:
                want[lid] = "red" if use > 100 else "amber"
        assert log["status"].to_dict() == want
        for lid, status in want.items():
            assert log.at[lid, "action_required"] == ACTIONS[status]
            assert log.at[lid, "owner"] == TICKET_VAR_LIMITS[lid][3]
        assert f"Breach log: {len(want)} row(s)" in cli_report


# ---------------------------------------------------------------- AC13 nothing else moves

R1_OUTPUT_SHA256 = "0637a787bdd3160dc98c154de345a1aedd046abc6878ac617bde9ad58bce93a0"    # taken on commit a11d8d8, before R2


def _without_code_line(text: str) -> list[str]:
    """The git commit line changes with every commit, so leave it out of comparisons."""
    return [x for x in text.splitlines() if not x.startswith("Code         : git")]


class TestAC13NothingElseMoves:
    def test_r0_total_unchanged(self):
        res = _run_cli("r0")
        assert res.returncode == 0 and re.search(r"Total\s+25\s+7,672\.52", res.stdout)

    def test_r1_output_unchanged(self, tmp_path, capsys):
        """Hash of R1's printed output as it was before R2 (git, library and log-path lines left out)."""
        from risklab.r1.report import main as r1_main
        assert r1_main(breach_log_path=tmp_path / "log.csv") == 0
        lines = [x for x in _without_code_line(capsys.readouterr().out)
                 if not x.startswith(("Python       :", "Breach log:"))]
        assert "var" not in "\n".join(lines).lower().replace("variab", "")
        assert hashlib.sha256("\n".join(lines).encode()).hexdigest() == R1_OUTPUT_SHA256


# ---------------------------------------------------------------- conventions in the header, AC14 README

def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text)


class TestAC14ReadmeAndConventions:
    def test_header_prints_conventions_and_20_factors(self, cli_report):
        header = _squash(cli_report.split("1. 1-day VaR")[0])
        for phrase in ("full revaluation", "250 business days (Mon-Fri) ending on the as-of date",
                       "95% -> 13th worst, 97.5% -> 7th, 99% -> 3rd", "Tied days count as separate days",
                       "average loss on the 6 worst days", "no carry or roll-down", "never from adding the desk figures",
                       "days / 365", "1-day is the official horizon"):
            assert phrase in header, phrase
        for f in load_yaml("config/var.yaml")["factors"]:
            assert re.search(rf"(?m)^  {f['name']}\s+.*\s{f['lh_days']}\s+SYNTHETIC$", cli_report), f["name"]

    def test_readme_sections_and_limitations(self):
        readme = (ROOT / "risklab" / "r2" / "README.md").read_text(encoding="utf-8")
        for title in ("Purpose", "How to run", "Inputs", "Outputs", "Conventions", "Stress window rule",
                      "Sample report", "Limitations"):
            assert re.search(rf"(?m)^## {title}", readme), title
        ticket = (ROOT / "tickets" / "R2.md").read_text(encoding="utf-8")
        wanted = ticket.split("## Limitations (copy into the README)")[1].split("## Build")[0]
        for item in re.split(r"(?m)^- ", wanted)[1:]:
            assert _squash(item).strip() in _squash(readme), item
        rule = re.search(r'"(The 12-month window since 2007.*?)"', ticket, re.S).group(1)
        assert _squash(rule) in _squash(readme)

    def test_top_level_readme_lists_r2(self):
        assert re.search(r"\| R2 \| \[.*\]\(risklab/r2/README\.md\) \| done \|", (ROOT / "README.md").read_text())

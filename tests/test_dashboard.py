"""Tests for R2.1 (dashboard export), grouped by the acceptance criteria in tickets/R2.1.md.

Known answers are the R1, R2 and R2.1 tickets'. Never change one to make a test pass.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys

import pytest

from risklab import ROOT, load_yaml
from risklab.dashboard.export import SCHEMA, incremental_var
from risklab.r0.loader import DESKS, load_book
from risklab.r1.breach_log import DEFAULT_PATH as BREACH_LOG
from risklab.r1.limits import load_all_limits
from risklab.r2.engine import TREASURY, compute, hs_es, hs_var
from risklab.r2.history import load_history

FILES = list(SCHEMA)


def _run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "risklab", *args], cwd=ROOT,
                          capture_output=True, text=True, encoding="utf-8", timeout=300)


def _strict(text: str):
    def no_constants(c):
        raise ValueError(f"not strict JSON: {c}")
    return json.loads(text, parse_constant=no_constants)


@pytest.fixture(scope="module")
def export(tmp_path_factory):
    """One export through the command line, exactly as a user runs it."""
    out = tmp_path_factory.mktemp("dash_a")
    before = BREACH_LOG.read_bytes() if BREACH_LOG.exists() else None
    res = _run_cli("dashboard", "--out", str(out))
    after = BREACH_LOG.read_bytes() if BREACH_LOG.exists() else None
    return dict(out=out, res=res, breach_before=before, breach_after=after,
                data={f: _strict((out / f).read_text(encoding="utf-8")) for f in FILES if (out / f).exists()})


@pytest.fixture(scope="module")
def rows(export):
    return {f: export["data"][f]["rows"] for f in FILES}


@pytest.fixture(scope="module")
def engine():
    book = load_book()
    return compute(book, load_history("normal", book.as_of), load_history("stress", book.as_of))


def _by(rows, key):
    return {r[key]: r for r in rows}


# ---------------------------------------------------------------- AC1 command

class TestAC1Command:
    def test_exits_zero_and_writes_exactly_six_files(self, export):
        assert export["res"].returncode == 0, export["res"].stderr
        assert sorted(p.name for p in export["out"].iterdir()) == sorted(FILES)

    def test_prints_each_file_with_rows_and_hash(self, export):
        out = export["res"].stdout
        for f in FILES:
            sha = hashlib.sha256((export["out"] / f).read_bytes()).hexdigest()[:12]
            n = len(export["data"][f]["rows"])
            assert f in out and f"{n} rows" in out and sha in out

    def test_help_lists_dashboard(self):
        res = _run_cli()
        assert res.returncode == 0 and "dashboard" in res.stdout


# ---------------------------------------------------------------- AC2 contract

class TestAC2Contract:
    @pytest.mark.parametrize("name", FILES)
    def test_rows_and_meta_with_contract_columns_in_order(self, export, name):
        doc = export["data"][name]
        assert list(doc) == ["rows", "meta"]
        assert doc["rows"], f"{name} has no rows"
        for r in doc["rows"]:
            assert list(r) == SCHEMA[name]
        labels = [m["label"] for m in doc["meta"]]
        assert labels == ["risklab/dashboard/export.py", "Run", "What"]
        assert doc["meta"][0]["type"] == "code"

    def test_row_counts(self, rows):
        assert len(rows["limits.json"]) == len(load_all_limits()) == 28
        assert [r["unit"] for r in rows["desk_risk.json"]] == DESKS + [TREASURY]
        assert [r["measure"] for r in rows["diversification.json"]] == ["VaR 99%", "ES 97.5%"]
        assert [r["window"] for r in rows["scenario_pnl.json"]] == ["normal"] * 250 + ["stress"] * 250
        assert [r["rank"] for r in rows["tail_days.json"]] == [1, 2, 3]

    def test_numbers_are_finite(self, rows):
        for name, rs in rows.items():
            for r in rs:
                for v in r.values():
                    if isinstance(v, float):
                        assert math.isfinite(v), name


# ---------------------------------------------------------------- AC3 same numbers as R1 and R2

class TestAC3SameNumbers:
    def test_known_answers(self, rows):
        firm = _by(rows["desk_risk.json"], "unit")[TREASURY]
        assert (firm["var_99"], firm["es_975"], firm["svar_99"]) == (23.53, 22.73, 99.52)
        assert (firm["var_limit"], firm["var_usage_pct"], firm["var_status"]) == (40.0, 58.8, "green")
        lim = _by(rows["limits.json"], "id")
        assert (lim["L3-C-ISS"]["usage_pct"], lim["L3-C-ISS"]["status"]) == (145.0, "red")
        assert (lim["L2-VAR-FX"]["usage_pct"], lim["L2-VAR-FX"]["status"]) == (105.0, "red")
        assert (lim["L3-C-EXP-AA"]["usage_pct"], lim["L3-C-EXP-AA"]["status"]) == (88.1, "amber")
        assert (lim["L2-VAR-EQ"]["usage_pct"], lim["L2-VAR-EQ"]["status"]) == (87.5, "amber")
        counts = {c: sum(r["status"] == c for r in rows["limits.json"]) for c in ("red", "amber", "green")}
        assert counts == {"red": 2, "amber": 2, "green": 24}

    def test_desk_figures_equal_the_engine(self, rows, engine):
        dr = _by(rows["desk_risk.json"], "unit")
        for u in DESKS + [TREASURY]:
            p, sp = engine.desks[u], engine.stress_desks[u]
            assert dr[u]["var_95"] == round(hs_var(p, 0.95), 2)
            assert dr[u]["var_975"] == round(hs_var(p, 0.975), 2)
            assert dr[u]["var_99"] == round(engine.var_99[u], 2)
            assert dr[u]["es_975"] == round(hs_es(p), 2)
            assert dr[u]["svar_99"] == round(engine.svar_99[u], 2)
            assert dr[u]["var_10d_est"] == round(engine.var_99[u] * math.sqrt(10), 2)

    def test_limit_ids_match_limits_yaml(self, rows):
        assert {r["id"] for r in rows["limits.json"]} == {lim.id for lim in load_all_limits()}

    def test_status_follows_the_rag_rule(self, rows):
        for r in rows["limits.json"]:
            expect = "red" if r["usage_pct"] > 100 else "amber" if r["usage_pct"] >= 85 else "green"
            assert r["status"] == expect, r["id"]

    def test_diversification_adds_up(self, rows):
        for r in rows["diversification.json"]:
            assert abs(r["sum_of_desks"] - r["treasury"] - r["benefit"]) <= 0.011


# ---------------------------------------------------------------- AC4 recomputable from the P&L vectors

class TestAC4Recomputable:
    @pytest.mark.parametrize("unit", DESKS + [TREASURY])
    def test_var_es_svar_from_vectors(self, rows, unit):
        dr = _by(rows["desk_risk.json"], "unit")[unit]
        normal = sorted(r[unit] for r in rows["scenario_pnl.json"] if r["window"] == "normal")
        stress = sorted(r[unit] for r in rows["scenario_pnl.json"] if r["window"] == "stress")
        assert round(-normal[2], 2) == dr["var_99"]
        assert round(-normal[6], 2) == dr["var_975"]
        assert round(-sum(normal[:6]) / 6, 2) == dr["es_975"]
        assert round(-stress[2], 2) == dr["svar_99"]

    def test_tail_days_are_the_three_worst(self, rows):
        normal = sorted((r for r in rows["scenario_pnl.json"] if r["window"] == "normal"), key=lambda r: r[TREASURY])
        assert [r["date"] for r in rows["tail_days.json"]] == [r["date"] for r in normal[:3]]


# ---------------------------------------------------------------- AC5 incremental VaR

class TestAC5Incremental:
    def test_known_answer_and_definition(self, rows, engine):
        dr = _by(rows["desk_risk.json"], "unit")
        assert dr[TREASURY]["incremental_var_99"] == dr[TREASURY]["var_99"]
        assert dr["FX"]["incremental_var_99"] == 2.01
        for d in DESKS:
            want = hs_var(engine.desks[TREASURY], 0.99) - hs_var(engine.desks[TREASURY] - engine.desks[d], 0.99)
            assert dr[d]["incremental_var_99"] == round(want, 2) == round(incremental_var(engine.desks, d), 2)


# ---------------------------------------------------------------- AC6 reproducible

class TestAC6Reproducible:
    def test_two_exports_are_byte_identical(self, export, tmp_path):
        res = _run_cli("dashboard", "--out", str(tmp_path))
        assert res.returncode == 0, res.stderr
        for f in FILES:
            assert (tmp_path / f).read_bytes() == (export["out"] / f).read_bytes(), f

    def test_run_info_fingerprint_and_hashes(self, rows):
        info = {r["key"]: r["value"] for r in rows["run_info.json"]}
        run = load_yaml("config/run.yaml")
        var_cfg = load_yaml("config/var.yaml")
        assert info["as_of"] == str(run["as_of_date"]) and info["seed"] == str(run["seed"])
        assert info["commit"]
        assert run["fx_snapshot_sha256"] in info["fx_snapshot"]
        for kind in ("normal", "stress"):
            path = var_cfg["files"][kind]
            assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() in info[f"{kind}_history"]


# ---------------------------------------------------------------- AC7 no side effects

class TestAC7NoSideEffects:
    def test_breach_log_untouched(self, export):
        assert export["breach_before"] == export["breach_after"]

    def test_writes_only_inside_the_out_folder(self, export):
        assert sorted(p.name for p in export["out"].iterdir()) == sorted(FILES)


# ---------------------------------------------------------------- AC8 order

class TestAC8Order:
    def test_red_then_amber_then_green_highest_usage_first(self, rows):
        order = {"red": 0, "amber": 1, "green": 2}
        keys = [(order[r["status"]], -r["usage_pct"]) for r in rows["limits.json"]]
        assert keys == sorted(keys)


# ---------------------------------------------------------------- AC9 dirty tree warning

class TestAC9DirtyWarning:
    def test_warning_matches_the_fingerprint(self, export, rows):
        commit = {r["key"]: r["value"] for r in rows["run_info.json"]}["commit"]
        warned = "WARNING: the code has uncommitted changes" in export["res"].stdout
        assert warned == (commit.endswith("-dirty") or commit == "unknown")

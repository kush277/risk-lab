"""Generate the two synthetic risk-factor histories from a fixed seed.

Run once (or whenever config/var.yaml changes on purpose):
    python -m risklab.r2.generate            # writes into data/synthetic/
    python -m risklab.r2.generate --out DIR  # writes somewhere else (used by tests)

Plain words: each day, draw 20 linked bell-curve moves, then multiply all 20 by
one shared random "size of the day". That gives fat tails (Student-t), and a
big day is big in every market at once. Finally, scale each column so that its
sample standard deviation is exactly the volatility stated in config/var.yaml.

The output CSVs are committed; `python -m risklab r2` only reads them.
"""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from risklab import ROOT, load_run_config, load_yaml

KINDS = ("normal", "stress")
STRESS_HEADER = "SYNTHETIC STRESS YEAR: not a real period"
DECIMALS = 6      # of a basis point or a percent


class CorrelationError(Exception):
    """Raised when a correlation matrix isn't positive definite."""


def correlation_matrix(cfg: dict, kind: str) -> np.ndarray:
    """Factor correlations, in the order of cfg['factors'].

    For the stress year, correlations inside an asset class move halfway to 1
    and cross-class ones are multiplied by 1.5 (capped at +/-0.95)."""
    corr, gen, factors = cfg["correlations"], cfg[kind], cfg["factors"]
    cross = {frozenset((a, b)): r for a, b, r in corr["cross"]}
    cap = gen["cross_class_cap"]
    out = np.eye(len(factors))
    for i, a in enumerate(factors):
        for j, b in enumerate(factors[:i]):
            if a["group"] == b["group"]:
                if a["group"] == "gsec":
                    g = corr["gsec"]
                    r = g["floor"] + g["slope"] * np.exp(-g["decay_per_year"] * abs(a["years"] - b["years"]))
                else:
                    r = corr["within"][a["group"]]
                r += gen["within_class_move_to_1"] * (1.0 - r)
            else:
                r = cross.get(frozenset((a["group"], b["group"])), 0.0) * gen["cross_class_multiplier"]
                r = min(max(r, -cap), cap)
            out[i, j] = out[j, i] = r
    return out


def cholesky(corr: np.ndarray, kind: str) -> np.ndarray:
    """Matrix square root used to link the factors. Stops if the correlations
    contradict each other (no real set of markets could have them all)."""
    smallest = np.linalg.eigvalsh(corr).min()
    if smallest <= 1e-10:
        raise CorrelationError(f"The {kind} correlation matrix is not positive definite "
                               f"(smallest eigenvalue {smallest:.6f}); nothing was written.")
    return np.linalg.cholesky(corr)


def draw(rng: np.random.Generator, chol: np.ndarray, vols: np.ndarray, n_days: int,
         degrees_of_freedom: float | None) -> np.ndarray:
    """n_days x factors of daily changes whose sample volatilities equal `vols`.
    degrees_of_freedom=None gives a plain bell curve (used by the tests)."""
    x = rng.standard_normal((n_days, len(vols))) @ chol.T
    if degrees_of_freedom is not None:
        x *= np.sqrt(degrees_of_freedom / rng.chisquare(degrees_of_freedom, size=(n_days, 1)))
    return x * (vols / x.std(axis=0, ddof=1))


def build(cfg: dict, kind: str, seed: int, as_of: date) -> pd.DataFrame:
    """One history: 250 rows, a label column (date or STRESS-nnn) and 20 factors."""
    gen, n = cfg[kind], cfg["window_days"]
    chol = cholesky(correlation_matrix(cfg, kind), kind)
    vols = np.array([f["vol"] for f in cfg["factors"]], dtype=float) * gen["vol_multiplier"]
    moves = draw(np.random.default_rng([seed, gen["stream"]]), chol, vols, n, gen["degrees_of_freedom"])
    df = pd.DataFrame(moves, columns=[f["name"] for f in cfg["factors"]])
    if kind == "normal":
        df.insert(0, "date", [d.date().isoformat() for d in pd.bdate_range(end=as_of, periods=n)])
    else:
        df.insert(0, "scenario", [f"STRESS-{i:03d}" for i in range(1, n + 1)])
    return df


def write(out_dir: Path, cfg: dict | None = None) -> list[Path]:
    """Build both files first, then write them, so a bad matrix writes nothing."""
    cfg, run = cfg or load_yaml("config/var.yaml"), load_run_config()
    built = [(out_dir / Path(cfg["files"][k]).name, k, build(cfg, k, run["seed"], run["as_of_date"])) for k in KINDS]
    out_dir.mkdir(parents=True, exist_ok=True)
    for path, kind, df in built:
        body = df.to_csv(index=False, lineterminator="\n", float_format=f"%.{DECIMALS}f")
        head = STRESS_HEADER + "\n" if kind == "stress" else ""
        path.write_bytes((head + body).encode("utf-8"))
    return [p for p, _, _ in built]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "synthetic", help="output folder")
    for p in write(ap.parse_args(argv).out):
        print(f"wrote {p}")


if __name__ == "__main__":
    main()

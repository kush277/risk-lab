"""risk-lab: a learning lab for market risk, built module by module (R0-R6)."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_yaml(rel_path: str) -> dict:
    with open(ROOT / rel_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_run_config() -> dict:
    """Read config/run.yaml (as-of date, seed, FX snapshot)."""
    cfg = load_yaml("config/run.yaml")
    if not isinstance(cfg["as_of_date"], date):
        cfg["as_of_date"] = date.fromisoformat(str(cfg["as_of_date"]))
    return cfg

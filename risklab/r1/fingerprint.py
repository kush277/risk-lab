"""Run fingerprint: which code and which library versions produced a report.

Two runs with the same fingerprint, as-of date, seed and snapshot hash must
print the same numbers. If they don't, something outside the code changed.
"""
from __future__ import annotations

import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version

from risklab import ROOT

LIBRARIES = ("numpy", "pandas", "scipy")


def git_commit() -> str:
    """Short commit hash, with '-dirty' if tracked files have uncommitted changes.

    Untracked files are ignored, the same rule `git describe --dirty` uses.
    Returns 'unknown' outside a git checkout."""
    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=30)
    try:
        head = git("rev-parse", "--short=12", "HEAD")
        if head.returncode != 0:
            return "unknown"
        dirty = git("status", "--porcelain", "--untracked-files=no").stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return head.stdout.strip() + ("-dirty" if dirty else "")


def library_versions() -> dict[str, str]:
    out = {}
    for lib in LIBRARIES:
        try:
            out[lib] = version(lib)
        except PackageNotFoundError:
            out[lib] = "not installed"
    return out


def fingerprint() -> dict[str, str]:
    return {"commit": git_commit(), "python": platform.python_version(), **library_versions()}

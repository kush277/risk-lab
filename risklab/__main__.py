"""Command-line entry point:  python -m risklab <module>

Modules available: r0, r1, r2
Dashboard data:    dashboard [--out <folder>]   (writes the dashboard's six data files)
"""
from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in {"-h", "--help"}:
        print(__doc__.strip())
        return 0
    cmd, rest = argv[0].lower(), argv[1:]
    if cmd == "r0":
        from risklab.r0.report import main as r0_main
        return r0_main(rest)
    if cmd == "r1":
        from risklab.r1.report import main as r1_main
        return r1_main(rest)
    if cmd == "r2":
        from risklab.r2.report import main as r2_main
        return r2_main(rest)
    if cmd == "dashboard":
        from risklab.dashboard.export import main as dashboard_main
        return dashboard_main(rest)
    print(f"Unknown module {argv[0]!r}. {__doc__.strip()}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())

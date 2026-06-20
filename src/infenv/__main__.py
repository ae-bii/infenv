"""Package entry point for ``python -m infenv``."""

from __future__ import annotations

import sys

from infenv.cli import main
from infenv.tui import run_tui


if __name__ == "__main__":
    if len(sys.argv) == 1:
        raise SystemExit(run_tui())
    raise SystemExit(main())

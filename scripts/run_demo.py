"""Reviewer demo entry point."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from infenv.demo import format_demo_summary, run_demo


def main() -> int:
    result = run_demo()
    print(format_demo_summary(result))
    return 0 if result.verifier_success else 1


if __name__ == "__main__":
    raise SystemExit(main())

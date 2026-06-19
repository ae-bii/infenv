"""Policy-attachment demo entry point."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from infenv.policy_demo import format_policy_attachment_summary
from infenv.policy_demo import run_policy_attachment_demo


def main() -> int:
    result = run_policy_attachment_demo()
    print(format_policy_attachment_summary(result))
    return (
        0
        if all(
            policy_result.success or policy_result.timeout
            for policy_result in result.policy_results
        )
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())

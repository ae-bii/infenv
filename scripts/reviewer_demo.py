"""Reviewer demo entry point for policy attachment."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def main() -> int:
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))

    from infenv.reviewer_demo import format_reviewer_demo_summary
    from infenv.reviewer_demo import run_reviewer_demo

    result = run_reviewer_demo()
    print(format_reviewer_demo_summary(result))
    if not result.generation_success or not result.validation_success:
        return 1
    if not result.scripted_from_prompt.success or not result.scripted_from_scene.success:
        return 1
    if not result.replay.success:
        return 1
    if not (result.vision_stub.success or result.vision_stub.timeout):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

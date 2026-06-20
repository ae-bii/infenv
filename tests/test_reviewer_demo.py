from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_reviewer_demo_script_runs_offline(tmp_path: Path) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "scripts/reviewer_demo.py",
            "--llm-provider",
            "mock",
            "--no-progress",
            "--save-dir",
            str(tmp_path / "reviewer_demo"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "Reviewer demo complete." in completed.stdout
    assert "doorkey" in completed.stdout
    assert "lava" in completed.stdout
    assert "dynamic" in completed.stdout
    assert "fourrooms" in completed.stdout

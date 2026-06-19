from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from infenv.demo import format_demo_summary, run_demo


def test_run_demo_writes_expected_artifacts(tmp_path: Path) -> None:
    output_dir = tmp_path / "demo"

    result = run_demo(output_dir)
    trace_payload = json.loads((output_dir / "trace.json").read_text(encoding="utf-8"))

    assert result.verifier_success is True
    assert (output_dir / "spec.json").exists()
    assert (output_dir / "preview.png").exists()
    assert (output_dir / "trace.json").exists()
    assert trace_payload["success"] is True
    assert trace_payload["actions"]
    assert "goal_success" in trace_payload["events"]


def test_demo_summary_matches_reviewer_output_shape(tmp_path: Path) -> None:
    result = run_demo(tmp_path / "demo")

    summary = format_demo_summary(result)

    assert "Demo complete." in summary
    assert f"Generated world: {result.spec_path}" in summary
    assert f"Screenshot: {result.preview_path}" in summary
    assert f"Trace: {result.trace_path}" in summary
    assert "Verifier: SUCCESS" in summary


def test_reviewer_demo_script_exits_successfully() -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/reviewer_demo.py"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "Reviewer demo complete." in completed.stdout
    assert "scripted_from_prompt" in completed.stdout
    assert "scripted_from_scene" in completed.stdout
    assert "vision_stub" in completed.stdout
    assert "replay" in completed.stdout

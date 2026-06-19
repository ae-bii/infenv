from __future__ import annotations

import json
from pathlib import Path

from infenv.policy_demo import format_policy_attachment_summary
from infenv.policy_demo import run_policy_attachment_demo


def test_policy_attachment_demo_writes_expected_artifacts(tmp_path: Path) -> None:
    output_dir = tmp_path / "demo_policy"

    result = run_policy_attachment_demo(output_dir)
    payload = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))

    assert (output_dir / "spec.json").exists()
    assert (output_dir / "preview.png").exists()
    assert (output_dir / "scripted_trace.json").exists()
    assert (output_dir / "random_trace.json").exists()
    assert (output_dir / "vision_stub_trace.json").exists()
    assert len(result.policy_results) == 3
    assert payload["policy_results"]

    summary = format_policy_attachment_summary(result)
    assert "Generated scene:" in summary
    assert "Policy results:" in summary
    assert "scripted" in summary
    assert "random" in summary
    assert "vision_stub" in summary

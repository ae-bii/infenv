from __future__ import annotations

from pathlib import Path

from infenv.validate_agent import validate_agent_run


def test_validate_agent_run_is_valid_for_mock_provider(tmp_path: Path) -> None:
    report = validate_agent_run(
        prompt="make a lava gap task and navigate to the goal",
        save_dir=tmp_path,
        llm_provider="mock",
        max_steps=10,
        show_progress=False,
    )

    assert report.valid is True
    assert len(report.checks) == 9
    assert (tmp_path / "trace.json").exists()
    assert (tmp_path / "summary.md").exists()
    assert (tmp_path / "validation_report.json").exists() is False

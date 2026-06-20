from __future__ import annotations

from pathlib import Path

from infenv.agent_loop import AgentHarness
from infenv.specs import AgentRunConfig


def test_agent_harness_runs_mock_end_to_end(tmp_path: Path) -> None:
    config = AgentRunConfig(
        prompt="make a door key task and navigate to the goal",
        llm_provider="mock",
        max_steps=20,
        save_frames=True,
        show_progress=False,
    )

    result = AgentHarness().run(config, save_dir=tmp_path)

    assert result["resolved"]["env_id"] == "MiniGrid-DoorKey-8x8-v0"
    assert result["run"]["steps"] > 0
    assert (tmp_path / "command.txt").exists()
    assert (tmp_path / "task_spec.json").exists()
    assert (tmp_path / "resolved_env_spec.json").exists()
    assert (tmp_path / "trace.json").exists()
    assert (tmp_path / "summary.md").exists()

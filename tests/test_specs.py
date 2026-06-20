from __future__ import annotations

from pathlib import Path

import pytest

from infenv import llm as llm_module
from infenv.llm import default_navigator_model
from infenv.llm import default_planner_model
from infenv.specs import AgentRunConfig, GoalSpec, ResolvedEnvSpec, TaskSpec


def test_specs_round_trip() -> None:
    goal = GoalSpec(kind="freeform", text="reach the goal")
    task = TaskSpec(
        prompt="make an empty room",
        mission="make an empty room",
        template="empty",
        goal=goal,
        size=8,
    )
    resolved = ResolvedEnvSpec(
        env_id="MiniGrid-Empty-8x8-v0",
        kwargs={},
        template="empty",
        mission="make an empty room",
        seed=7,
        task=task,
    )
    config = AgentRunConfig(prompt="make an empty room")

    assert TaskSpec.model_validate(task.model_dump()).template == "empty"
    assert ResolvedEnvSpec.model_validate(resolved.model_dump()).env_id == "MiniGrid-Empty-8x8-v0"
    assert config.llm_provider == "openai"


def test_agent_run_config_reads_exported_llm_model_from_env_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / ".env").write_text("export INFENV_LLM_MODEL=shared-model\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("INFENV_LLM_MODEL", raising=False)
    monkeypatch.delenv("INFENV_PLANNER_MODEL", raising=False)
    monkeypatch.delenv("INFENV_NAVIGATOR_MODEL", raising=False)
    monkeypatch.setattr(llm_module, "_DOTENV_LOADED", False)

    assert default_planner_model() == "shared-model"
    assert default_navigator_model() == "shared-model"

    config = AgentRunConfig(prompt="make an empty room")

    assert config.planner_model == "shared-model"
    assert config.navigator_model == "shared-model"

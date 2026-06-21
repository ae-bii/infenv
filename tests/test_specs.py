from __future__ import annotations

from pathlib import Path
from typing import Any
from typing import cast

import pytest

from infenv import llm as llm_module
from infenv.commands import LLMConfigUpdate
from infenv.config import apply_llm_config
from infenv.config import current_llm_config
from infenv.config import save_current_config_to_dotenv
from infenv.llm import default_navigator_model
from infenv.llm import default_planner_model
from infenv.specs import AgentRunConfig, GoalSpec, ResolvedEnvSpec, SceneObjectSpec, TaskSpec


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


def test_task_spec_normalizes_template_aliases() -> None:
    task = TaskSpec(
        prompt="make a door key task",
        mission="make a door key task",
        template="PickupObj",
    )

    assert task.template == "fetch"


def test_specs_normalize_case_insensitive_enum_values() -> None:
    goal = GoalSpec(kind=cast(Any, "Pickup"), text="pick it up")
    scene_object = SceneObjectSpec(type=cast(Any, "Key"), x=1, y=1)
    task = TaskSpec(
        prompt="make a room",
        mission="make a room",
        backend=cast(Any, "MiniGrid"),
        template="DoorKey",
    )

    assert goal.kind == "pickup"
    assert scene_object.type == "key"
    assert task.backend == "minigrid"
    assert task.template == "door_key"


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


def test_timeout_config_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / ".env").write_text(
        "\n".join(
            [
                "OPENAI_TIMEOUT_SECONDS=11",
                "INFENV_PLANNER_TIMEOUT_SECONDS=22",
                "INFENV_NAVIGATOR_TIMEOUT_SECONDS=33",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("INFENV_PLANNER_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("INFENV_NAVIGATOR_TIMEOUT_SECONDS", raising=False)
    monkeypatch.setattr(llm_module, "_DOTENV_LOADED", False)

    config = current_llm_config()

    assert config["OPENAI_TIMEOUT_SECONDS"] == "11"
    assert config["INFENV_PLANNER_TIMEOUT_SECONDS"] == "22"
    assert config["INFENV_NAVIGATOR_TIMEOUT_SECONDS"] == "33"

    changed = apply_llm_config(
        LLMConfigUpdate(
            openai_timeout_seconds=44,
            planner_timeout_seconds=55,
            navigator_timeout_seconds=66,
        )
    )

    assert changed["OPENAI_TIMEOUT_SECONDS"] == "44"
    assert changed["INFENV_PLANNER_TIMEOUT_SECONDS"] == "55"
    assert changed["INFENV_NAVIGATOR_TIMEOUT_SECONDS"] == "66"

    saved_path = save_current_config_to_dotenv()
    saved_text = saved_path.read_text(encoding="utf-8")

    assert "OPENAI_TIMEOUT_SECONDS=44" in saved_text
    assert "INFENV_PLANNER_TIMEOUT_SECONDS=55" in saved_text
    assert "INFENV_NAVIGATOR_TIMEOUT_SECONDS=66" in saved_text

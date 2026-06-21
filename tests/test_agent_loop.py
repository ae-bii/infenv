from __future__ import annotations

import json
from pathlib import Path

import pytest

from infenv.agent_loop import AgentHarness
from infenv.llm import MockLLMClient
from infenv.llm import StructuredOutputError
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
    assert (tmp_path / "planner_plan.json").exists()
    assert (tmp_path / "planner_plan.md").exists()
    assert (tmp_path / "trace.json").exists()
    assert (tmp_path / "summary.md").exists()
    assert (tmp_path / "run.gif").exists()


def test_agent_harness_emits_progress_statuses(tmp_path: Path, monkeypatch) -> None:
    messages: list[str] = []

    def fake_write(message: str, *args, **kwargs) -> None:
        messages.append(message)

    monkeypatch.setattr("infenv.progress.tqdm.write", fake_write)
    monkeypatch.setattr(
        "infenv.agent_loop.make_llm_client", lambda *args, **kwargs: MockLLMClient()
    )

    config = AgentRunConfig(
        prompt="make a door key task and navigate to the goal",
        llm_provider="openai",
        planner_model="deepseek-v4-flash",
        navigator_model="deepseek-v4-flash",
        max_steps=20,
        save_frames=False,
        show_progress=True,
    )

    AgentHarness().run(config, save_dir=tmp_path)

    assert any(
        "planning prompt with model=deepseek-v4-flash via OpenAI-compatible client" in message
        for message in messages
    )
    assert any("compiled task" in message for message in messages)
    assert any("navigating" in message for message in messages)
    assert any("finished agent run" in message for message in messages)


class FailingLLM:
    def complete_json_raw(self, *, system: str, prompt: str, schema: dict[str, object]) -> str:
        del system, prompt, schema
        raise TimeoutError("Request timed out")

    def complete_json(
        self, *, system: str, prompt: str, schema: dict[str, object]
    ) -> dict[str, object]:
        del system, prompt, schema
        raise AssertionError("complete_json should not be called directly")

    def complete_text(self, *, system: str, prompt: str) -> str:
        del system, prompt
        raise AssertionError("timeout retry should stay in schema mode")


class InvalidTemplateLLM:
    def __init__(self) -> None:
        self.text_calls = 0

    def complete_json_raw(self, *, system: str, prompt: str, schema: dict[str, object]) -> str:
        del system, prompt, schema
        return """
{
  "prompt": "invent a brand new maze topology that is not a stock MiniGrid template",
  "mission": "invent a brand new maze topology that is not a stock MiniGrid template",
  "backend": "MiniGrid",
  "template": "NotATemplate",
  "env_id": null,
  "seed": 0,
  "difficulty": 1,
  "size": null,
  "width": null,
  "height": null,
  "num_rooms": null,
  "num_objects": null,
  "num_distractors": 0,
  "num_obstacles": 0,
  "colors": [],
  "object_types": [],
  "goal": {"kind": "Pickup", "text": "pick it up"},
  "requires_navigation": true,
  "use_custom_layout": false,
  "custom_layout_hint": null
}
"""

    def complete_json(
        self, *, system: str, prompt: str, schema: dict[str, object]
    ) -> dict[str, object]:
        del system, prompt, schema
        raise AssertionError("complete_json should not be called directly")

    def complete_text(self, *, system: str, prompt: str) -> str:
        del system, prompt
        self.text_calls += 1
        return """
{
  "prompt": "invent a brand new maze topology that is not a stock MiniGrid template",
  "mission": "invent a brand new maze topology that is not a stock MiniGrid template",
  "backend": "MiniGrid",
  "template": "NotATemplate",
  "env_id": null,
  "seed": 0,
  "difficulty": 1,
  "size": null,
  "width": null,
  "height": null,
  "num_rooms": null,
  "num_objects": null,
  "num_distractors": 0,
  "num_obstacles": 0,
  "colors": [],
  "object_types": [],
  "goal": {"kind": "Pickup", "text": "pick it up"},
  "requires_navigation": true,
  "use_custom_layout": false,
  "custom_layout_hint": null
}
"""


def test_agent_harness_writes_planner_failure_artifacts(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        "infenv.agent_loop.make_llm_client",
        lambda *args, **kwargs: FailingLLM(),
    )

    config = AgentRunConfig(
        prompt="invent a brand new maze topology that is not a stock MiniGrid template",
        llm_provider="openai",
        planner_model="deepseek-v4-flash",
        max_steps=20,
        save_frames=False,
        show_progress=False,
    )

    with pytest.raises(StructuredOutputError):
        AgentHarness().run(config, save_dir=tmp_path)

    assert (tmp_path / "command.txt").exists()
    assert (tmp_path / "planner_error.txt").exists()
    assert (tmp_path / "planner_error.json").exists()
    assert (tmp_path / "planner_raw_response.txt").exists()
    assert not (tmp_path / "task_spec.json").exists()
    assert not (tmp_path / "trace.json").exists()


def test_agent_harness_planner_error_artifact_includes_payload(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        "infenv.agent_loop.make_llm_client",
        lambda *args, **kwargs: InvalidTemplateLLM(),
    )

    config = AgentRunConfig(
        prompt="invent a brand new maze topology that is not a stock MiniGrid template",
        llm_provider="openai",
        planner_model="deepseek-v4-flash",
        max_steps=20,
        save_frames=False,
        show_progress=False,
    )

    with pytest.raises(StructuredOutputError):
        AgentHarness().run(config, save_dir=tmp_path)

    artifact = json.loads((tmp_path / "planner_error.json").read_text(encoding="utf-8"))
    assert artifact["attempts"][0]["payload"]["template"] == "NotATemplate"
    assert artifact["attempts"][0]["payload"]["backend"] == "MiniGrid"

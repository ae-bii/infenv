from __future__ import annotations

import pytest

from infenv.llm import MockLLMClient, OpenAIClient, make_llm_client
from infenv.specs import TaskSpec


def test_mock_llm_plans_known_template() -> None:
    client = make_llm_client("mock", "gpt-5.5")
    payload = client.complete_json(
        system="planner",
        prompt="seed=3\ncommand=make a door key task and navigate to the goal",
        schema=TaskSpec.model_json_schema(),
    )
    task = TaskSpec.model_validate(payload)

    assert isinstance(client, MockLLMClient)
    assert task.template == "door_key"
    assert task.seed == 3
    assert task.mission == "make a door key task and navigate to the goal"


def test_mock_llm_returns_navigation_action() -> None:
    client = MockLLMClient()
    payload = client.complete_json(
        system="navigator",
        prompt="choose an action",
        schema={"type": "object", "properties": {"action": {}, "reason": {}}},
    )

    assert payload["action"] == "forward"
    assert "mock" in payload["reason"]


def test_openai_client_fails_when_api_key_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    client = OpenAIClient("gpt-5.5")

    with pytest.raises(RuntimeError, match="OPENAI_API_KEY is missing"):
        client.complete_text(system="x", prompt="y")

from __future__ import annotations

import json

import pytest

from infenv.llm import StructuredOutputError
from infenv.policies.llm_navigator import LLMNavigatorPolicy


class FakeLLM:
    def __init__(self, payload: dict[str, str]):
        self.payload = payload

    def complete_json_raw(self, *, system: str, prompt: str, schema: dict[str, object]) -> str:
        del system, prompt, schema
        return json.dumps(self.payload)

    def complete_json(
        self, *, system: str, prompt: str, schema: dict[str, object]
    ) -> dict[str, str]:
        del system, prompt, schema
        return dict(self.payload)

    def complete_text(self, *, system: str, prompt: str) -> str:
        del system, prompt
        return json.dumps(self.payload)


def test_llm_navigator_returns_valid_action() -> None:
    policy = LLMNavigatorPolicy(FakeLLM({"action": "right", "reason": "turn"}))
    policy.reset({})

    action = policy.act(
        {"image": object(), "direction": 0, "mission": "go"},
        info={"mission": "go", "env_id": "MiniGrid-Empty-8x8-v0", "template": "empty"},
    )

    assert action == "right"
    assert policy.last_reason == "turn"


def test_llm_navigator_raises_on_invalid_actions() -> None:
    policy = LLMNavigatorPolicy(FakeLLM({"action": "invalid", "reason": "bad"}))
    policy.reset({})

    with pytest.raises(StructuredOutputError) as excinfo:
        policy.act(
            {"image": object(), "direction": 0, "mission": "go"},
            info={"mission": "go", "env_id": "MiniGrid-Empty-8x8-v0", "template": "empty"},
        )

    assert "NavigatorResponse" in str(excinfo.value)
    assert policy.last_reason is None

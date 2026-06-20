from __future__ import annotations

from infenv.policies.llm_navigator import LLMNavigatorPolicy


class FakeLLM:
    def __init__(self, payload: dict[str, str]):
        self.payload = payload

    def complete_json(self, *, system: str, prompt: str, schema: dict[str, object]) -> dict[str, str]:
        del system, prompt, schema
        return dict(self.payload)

    def complete_text(self, *, system: str, prompt: str) -> str:
        del system, prompt
        return "text"


def test_llm_navigator_returns_valid_action() -> None:
    policy = LLMNavigatorPolicy(FakeLLM({"action": "right", "reason": "turn"}))
    policy.reset({})

    action = policy.act(
        {"image": object(), "direction": 0, "mission": "go"},
        info={"mission": "go", "env_id": "MiniGrid-Empty-8x8-v0", "template": "empty"},
    )

    assert action == "right"
    assert policy.last_reason == "turn"


def test_llm_navigator_defaults_invalid_actions_to_done() -> None:
    policy = LLMNavigatorPolicy(FakeLLM({"action": "invalid", "reason": "bad"}))
    policy.reset({})

    action = policy.act(
        {"image": object(), "direction": 0, "mission": "go"},
        info={"mission": "go", "env_id": "MiniGrid-Empty-8x8-v0", "template": "empty"},
    )

    assert action == "done"
    assert policy.last_reason is not None

from __future__ import annotations

import sys
from types import ModuleType
from types import SimpleNamespace

import pytest

from infenv.actions import GridAction
from infenv.policies.llm_policy import LLMPolicy
from infenv.policies.llm_policy import parse_action


def test_parse_action_handles_pickup_without_accidental_up_match() -> None:
    assert parse_action("Please PICKUP the can.") == GridAction("PICKUP")


def test_llm_policy_mock_mode_returns_the_mock_action() -> None:
    policy = LLMPolicy(provider="mock", mock_response="Move left.")
    policy.reset({"goal": {"type": "pickup", "target": "can_1"}})

    assert policy.act({"agent": {"position": [1, 1]}}) == GridAction("LEFT")


def test_llm_policy_rejects_unknown_provider() -> None:
    with pytest.raises(ValueError, match="unsupported LLM provider"):
        LLMPolicy(provider="bogus")


def test_llm_policy_passes_openai_base_url(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.com/v1")
    monkeypatch.setenv("OPENAI_TIMEOUT_SECONDS", "12.5")

    captured: dict[str, str] = {}
    create_kwargs: dict[str, object] = {}

    class FakeResponses:
        def create(self, **kwargs):  # noqa: ANN003
            create_kwargs.update(kwargs)
            return SimpleNamespace(output_text="WAIT")

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.responses = FakeResponses()

    fake_module = ModuleType("openai")
    setattr(fake_module, "OpenAI", FakeOpenAI)
    monkeypatch.setitem(sys.modules, "openai", fake_module)

    policy = LLMPolicy(provider="openai")
    policy.reset({"goal": {"type": "pickup", "target": "can_1"}})

    assert policy.act({"agent": {"position": [1, 1]}}) == GridAction("WAIT")
    assert captured["base_url"] == "https://example.com/v1"
    assert isinstance(create_kwargs["input"], str)
    assert create_kwargs["timeout"] == 12.5

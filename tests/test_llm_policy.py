from __future__ import annotations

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

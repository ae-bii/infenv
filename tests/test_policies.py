from __future__ import annotations

import importlib
import sys
from pathlib import Path

from infenv.policies.mock_navigator import MockNavigatorPolicy
from infenv.policies.random_policy import RandomPolicy
from infenv.policies.replay_policy import ReplayPolicy
from infenv.policies.vision_stub import VisionStubPolicy


class DummyActionSpace:
    def sample(self) -> int:
        return 2


def test_random_policy_samples_from_action_space() -> None:
    policy = RandomPolicy(DummyActionSpace())
    policy.reset({})

    assert policy.act(None) == 2


def test_mock_and_vision_policies_progress_through_actions() -> None:
    mock = MockNavigatorPolicy()
    vision = VisionStubPolicy()

    mock.reset({})
    vision.reset({})

    assert mock.act(None) == "forward"
    assert vision.act(None) == "forward"


def test_replay_policy(tmp_path: Path) -> None:
    trace_path = tmp_path / "trace.json"
    trace_path.write_text('[{"action": "left"}, {"action": "pickup"}]', encoding="utf-8")
    replay = ReplayPolicy(trace_path)
    replay.reset({})

    assert replay.act(None) == "left"
    assert replay.act(None) == "pickup"
    assert replay.act(None) == "done"


def test_policy_factory_does_not_import_pygame_eagerly() -> None:
    sys.modules.pop("pygame", None)
    sys.modules.pop("infenv.policy_factory", None)

    importlib.import_module("infenv.policy_factory")

    assert "pygame" not in sys.modules

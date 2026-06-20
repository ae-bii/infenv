from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from infenv.llm import StructuredOutputAttempt
from infenv.llm import StructuredOutputError
from infenv.runner import PolicyRunner


class DummyEnv:
    def __init__(self):
        self.action_space = SimpleNamespace(sample=lambda: 2)
        self.closed = False
        self.step_calls = 0

    def reset(self):
        self.step_calls = 0
        return (
            {"image": np.zeros((4, 4, 3), dtype=np.uint8), "direction": 0, "mission": "demo"},
            {
                "mission": "demo",
                "env_id": "MiniGrid-Empty-8x8-v0",
                "template": "empty",
                "task": {"template": "empty"},
                "inventory": [],
                "agent_position": (1, 1),
            },
        )

    def step(self, action):
        del action
        self.step_calls += 1
        return (
            {"image": np.zeros((4, 4, 3), dtype=np.uint8), "direction": 0, "mission": "demo"},
            1.0,
            True,
            False,
            {
                "mission": "demo",
                "env_id": "MiniGrid-Empty-8x8-v0",
                "template": "empty",
                "task": {"template": "empty"},
                "inventory": ["key"],
                "agent_position": (2, 1),
            },
        )

    def render(self):
        return np.zeros((4, 4, 3), dtype=np.uint8)

    def close(self):
        self.closed = True


class DummyPolicy:
    def __init__(self):
        self.last_reason = "dummy"
        self.reset_payload = None

    def reset(self, task):
        self.reset_payload = task

    def act(self, obs, info=None):
        del obs, info
        return "forward"


class FailingPolicy:
    def __init__(self):
        self.last_reason = None

    def reset(self, task):
        del task

    def act(self, obs, info=None):
        del obs, info
        raise StructuredOutputError(
            component="navigator",
            expected_type="NavigatorResponse",
            model="deepseek-v4-flash",
            client_label="OpenAI-compatible client",
            attempts=[
                StructuredOutputAttempt(
                    attempt=1,
                    mode="schema",
                    error="JSONDecodeError: invalid JSON",
                    raw_response="not json",
                ),
                StructuredOutputAttempt(
                    attempt=2,
                    mode="repair",
                    error="JSONDecodeError: invalid JSON",
                    raw_response="still not json",
                ),
            ],
        )


def test_policy_runner_writes_trace_and_summary(tmp_path: Path) -> None:
    env = DummyEnv()
    policy = DummyPolicy()
    runner = PolicyRunner(env, policy, max_steps=3, save_dir=tmp_path, save_frames=True)

    result = runner.run()

    assert result["success"] is True
    assert result["steps"] == 1
    assert result["trace"][0]["action"] == "forward"
    assert (tmp_path / "trace.json").exists()
    assert (tmp_path / "run_result.json").exists()
    assert (tmp_path / "summary.md").exists()
    assert (tmp_path / "preview.png").exists()
    assert any((tmp_path / "frames").glob("*.png"))


def test_policy_runner_writes_failure_artifacts(tmp_path: Path) -> None:
    env = DummyEnv()
    policy = FailingPolicy()
    runner = PolicyRunner(env, policy, max_steps=3, save_dir=tmp_path, save_frames=True)

    with pytest.raises(StructuredOutputError):
        runner.run()

    assert (tmp_path / "trace.json").exists()
    assert (tmp_path / "run_result.json").exists()
    assert (tmp_path / "summary.md").exists()
    assert (tmp_path / "preview.png").exists()
    assert (tmp_path / "navigator_error.txt").exists()
    assert (tmp_path / "navigator_error.json").exists()
    assert (tmp_path / "navigator_raw_response.txt").exists()

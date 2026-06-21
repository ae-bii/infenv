from __future__ import annotations

from pathlib import Path
from threading import Event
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
        self.close_called = False

    def reset(self, task):
        self.reset_payload = task

    def act(self, obs, info=None):
        del obs, info
        return "forward"

    def close(self):
        self.close_called = True


class NonTerminatingEnv(DummyEnv):
    def step(self, action):
        del action
        self.step_calls += 1
        return (
            {"image": np.zeros((4, 4, 3), dtype=np.uint8), "direction": 0, "mission": "demo"},
            0.1,
            False,
            False,
            {
                "mission": "demo",
                "env_id": "MiniGrid-Empty-8x8-v0",
                "template": "empty",
                "task": {"template": "empty"},
                "inventory": [],
                "agent_position": (1 + self.step_calls, 1),
            },
        )


class FailingPolicy:
    def __init__(self):
        self.last_reason = None
        self.close_called = False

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

    def close(self):
        self.close_called = True


def test_policy_runner_writes_trace_and_summary(tmp_path: Path) -> None:
    env = DummyEnv()
    policy = DummyPolicy()
    runner = PolicyRunner(env, policy, max_steps=3, save_dir=tmp_path, save_frames=True)

    result = runner.run()

    assert result["success"] is True
    assert result["steps"] == 1
    assert policy.close_called is True
    assert result["trace"][0]["action"] == "forward"
    assert "navigator_plan" not in result
    assert (tmp_path / "trace.json").exists()
    assert (tmp_path / "run_result.json").exists()
    assert (tmp_path / "summary.md").exists()
    assert (tmp_path / "preview.png").exists()
    assert result["animation_gif"].endswith("run.gif")
    assert (tmp_path / "run.gif").exists()
    assert any((tmp_path / "frames").glob("*.png"))


class MacroPolicy(DummyPolicy):
    def export_plan_trace(self):
        return [
            {
                "step_count": 0,
                "source": "llm",
                "mode": "explore",
                "target": None,
                "max_actions": 2,
                "reason": "scan the room",
                "planned_actions": ["forward", "right"],
            }
        ]


def test_policy_runner_writes_navigator_plan_artifacts(tmp_path: Path) -> None:
    env = DummyEnv()
    policy = MacroPolicy()
    runner = PolicyRunner(env, policy, max_steps=3, save_dir=tmp_path, save_frames=False)

    result = runner.run()

    assert result["navigator_plan"][0]["mode"] == "explore"
    assert (tmp_path / "navigator_plan.json").exists()
    assert (tmp_path / "navigator_plan.md").exists()


def test_policy_runner_writes_failure_artifacts(tmp_path: Path) -> None:
    env = DummyEnv()
    policy = FailingPolicy()
    runner = PolicyRunner(env, policy, max_steps=3, save_dir=tmp_path, save_frames=True)

    with pytest.raises(StructuredOutputError):
        runner.run()

    assert policy.close_called is True
    assert (tmp_path / "trace.json").exists()
    assert (tmp_path / "run_result.json").exists()
    assert (tmp_path / "summary.md").exists()
    assert (tmp_path / "preview.png").exists()
    assert (tmp_path / "run.gif").exists()
    assert (tmp_path / "navigator_error.txt").exists()
    assert (tmp_path / "navigator_error.json").exists()
    assert (tmp_path / "navigator_raw_response.txt").exists()


def test_policy_runner_emits_event_callbacks(tmp_path: Path) -> None:
    env = DummyEnv()
    policy = DummyPolicy()
    events: list[dict[str, object]] = []
    runner = PolicyRunner(
        env,
        policy,
        max_steps=3,
        save_dir=tmp_path,
        save_frames=False,
        show_progress=False,
        event_callback=events.append,
    )

    result = runner.run()

    assert result["success"] is True
    assert [event["type"] for event in events] == [
        "run_started",
        "step_started",
        "step_finished",
        "run_finished",
    ]
    assert events[2]["action"] == "forward"
    assert events[2]["agent_position"] == (2, 1)


def test_policy_runner_cancelled_before_first_step_writes_partial_artifacts(
    tmp_path: Path,
) -> None:
    env = DummyEnv()
    policy = DummyPolicy()
    cancel_event = Event()
    cancel_event.set()
    runner = PolicyRunner(
        env,
        policy,
        max_steps=3,
        save_dir=tmp_path,
        save_frames=False,
        cancel_event=cancel_event,
    )

    result = runner.run()

    assert result["cancelled"] is True
    assert result["success"] is False
    assert result["steps"] == 0
    assert policy.close_called is True
    assert env.step_calls == 0
    assert (tmp_path / "trace.json").exists()
    assert (tmp_path / "run_result.json").exists()
    assert (tmp_path / "summary.md").exists()


def test_policy_runner_cancelled_after_one_step_writes_partial_artifacts(
    tmp_path: Path,
) -> None:
    env = NonTerminatingEnv()
    policy = DummyPolicy()
    cancel_event = Event()

    def on_event(event: dict[str, object]) -> None:
        if event.get("type") == "step_finished":
            cancel_event.set()

    runner = PolicyRunner(
        env,
        policy,
        max_steps=5,
        save_dir=tmp_path,
        save_frames=False,
        event_callback=on_event,
        cancel_event=cancel_event,
    )

    result = runner.run()

    assert result["cancelled"] is True
    assert result["success"] is False
    assert result["steps"] == 1
    assert policy.close_called is True
    assert env.step_calls == 1
    assert (tmp_path / "run_result.json").exists()

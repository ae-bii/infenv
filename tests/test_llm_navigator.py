from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np

from infenv.llm import StructuredOutputAttempt
from infenv.policies.llm_navigator import LLMNavigatorPolicy
from infenv.policies.llm_navigator import _salvage_navigation_macro
from infenv.runner import PolicyRunner


class SequenceLLM:
    def __init__(self, payloads: list[dict[str, object]]):
        self.payloads = list(payloads)
        self.calls = 0
        self.prompts: list[str] = []

    def complete_json_raw(self, *, system: str, prompt: str, schema: dict[str, object]) -> str:
        del system, schema
        self.prompts.append(prompt)
        self.calls += 1
        payload = self.payloads.pop(0)
        return json.dumps(payload)

    def complete_json(
        self, *, system: str, prompt: str, schema: dict[str, object]
    ) -> dict[str, object]:
        del system, prompt, schema
        raise AssertionError("navigator should request raw structured JSON")

    def complete_text(self, *, system: str, prompt: str) -> str:
        del system, prompt
        raise AssertionError("valid navigator JSON should not need repair text")


class TimeoutThenSuccessLLM(SequenceLLM):
    def __init__(self, payloads: list[dict[str, object]]):
        super().__init__(payloads)
        self.failed_once = False

    def complete_json_raw(self, *, system: str, prompt: str, schema: dict[str, object]) -> str:
        del system, schema
        self.prompts.append(prompt)
        self.calls += 1
        if not self.failed_once:
            self.failed_once = True
            raise TimeoutError("Request timed out")
        payload = self.payloads.pop(0)
        return json.dumps(payload)


class NonTerminatingEnv:
    def __init__(self):
        self.action_space = SimpleNamespace(sample=lambda: 2)
        self.step_calls = 0

    def reset(self):
        self.step_calls = 0
        return _obs(), _info(step_count=0)

    def step(self, action):
        del action
        self.step_calls += 1
        return _obs(), 0.0, False, False, _info(step_count=self.step_calls)

    def render(self):
        return np.zeros((4, 4, 3), dtype=np.uint8)

    def close(self):
        pass


def test_llm_navigator_calls_llm_for_each_decision() -> None:
    llm = SequenceLLM(
        [
            {
                "action": "right",
                "reason": "turn to inspect the room",
                "intent": "inspect the room",
            },
            {
                "action": "left",
                "reason": "turn back after inspecting",
                "intent": "return to start",
            },
        ]
    )
    policy = LLMNavigatorPolicy(llm)
    policy.reset({})

    first = policy.act(_obs(), info=_info(step_count=0))
    policy.observe_transition(action=first, reward=0.0)
    second = policy.act(_obs(), info=_info(step_count=1))

    assert first == "right"
    assert second == "left"
    assert llm.calls == 2
    assert policy.last_reason == "turn back after inspecting"


def test_llm_navigator_trace_records_llm_reason_and_decision(tmp_path) -> None:
    llm = SequenceLLM(
        [
            {
                "action": "right",
                "reason": "check the adjacent hallway",
                "intent": "check hallway",
            },
            {
                "action": "done",
                "reason": "stop after verifying state",
                "intent": "stop",
            },
        ]
    )
    env = NonTerminatingEnv()
    policy = LLMNavigatorPolicy(llm)
    runner = PolicyRunner(env, policy, max_steps=5, save_dir=tmp_path, save_frames=False)

    result = runner.run()

    assert llm.calls == 2
    assert result["trace"][0]["llm_reason"] == "check the adjacent hallway"
    assert result["trace"][1]["action"] == "done"
    assert result["navigator_plan"][0]["source"] == "llm"
    assert result["navigator_plan"][0]["action"] == "right"
    assert result["navigator_plan"][0]["intent"] == "check hallway"
    assert result["navigator_plan"][1]["reason"] == "stop after verifying state"


def test_llm_navigator_next_prompt_includes_failed_outcome() -> None:
    llm = SequenceLLM(
        [
            {
                "action": "forward",
                "reason": "try moving toward the goal",
                "intent": "move toward goal",
            },
            {
                "action": "right",
                "reason": "the previous move failed, so turn",
                "intent": "recover",
            },
        ]
    )
    policy = LLMNavigatorPolicy(llm)
    policy.reset({})

    first = policy.act(_obs(), info=_info(step_count=0))
    policy.observe_transition(action=first, reward=0.0)
    policy.act(_obs(), info=_info(step_count=1))

    assert llm.calls == 2
    assert "Last action: forward" in llm.prompts[1]
    assert "Last reward: 0.0" in llm.prompts[1]
    assert "Agent position: (1, 1)" in llm.prompts[1]
    assert "Direction mapping: 0=east, 1=south, 2=west, 3=north" in llm.prompts[1]
    assert "Front position: (2, 1)" in llm.prompts[1]
    assert "Relevant objects:" in llm.prompts[1]
    assert "Visible objects:" not in llm.prompts[1]


def test_llm_navigator_shrinks_prompt_after_timeout() -> None:
    llm = TimeoutThenSuccessLLM(
        [
            {
                "action": "right",
                "reason": "retry with a smaller prompt",
                "intent": "recover",
            }
        ]
    )
    policy = LLMNavigatorPolicy(llm)
    policy.reset({})

    action = policy.act(_obs(), info=_info(step_count=0, many_objects=True))

    assert action == "right"
    assert llm.calls == 2
    assert len(llm.prompts) == 2
    assert len(llm.prompts[1]) < len(llm.prompts[0])
    assert "prompt_tier" in policy.export_plan_trace()[0]
    assert policy.export_plan_trace()[0]["prompt_tier"] in {"reduced", "minimal"}


def test_salvage_navigation_macro_keeps_explicit_pickup_action() -> None:
    macro = _salvage_navigation_macro(
        StructuredOutputAttempt(
            attempt=1,
            mode="schema",
            error="JSONDecodeError: invalid json",
            raw_response="""
Looking at the environment, I can see the key nearby.

**Action: pickup**
""",
        )
    )

    assert macro is not None
    assert macro.action == "pickup"
    assert macro.max_actions == 1


def test_salvage_navigation_macro_uses_last_explicit_action() -> None:
    macro = _salvage_navigation_macro(
        StructuredOutputAttempt(
            attempt=1,
            mode="schema",
            error="JSONDecodeError: invalid json",
            raw_response="""
**Action: forward**
Move closer to the key.

**Next action:** pickup
""",
        )
    )

    assert macro is not None
    assert macro.action == "pickup"


def test_salvage_navigation_macro_accepts_bare_primitive_action() -> None:
    macro = _salvage_navigation_macro(
        StructuredOutputAttempt(
            attempt=1,
            mode="schema",
            error="JSONDecodeError: invalid json",
            raw_response="right",
        )
    )

    assert macro is not None
    assert macro.action == "right"
    assert macro.reason == "right"


def _obs() -> dict[str, object]:
    return {
        "image": np.zeros((4, 4, 3), dtype=np.uint8),
        "direction": 0,
        "mission": "demo",
    }


def _info(*, step_count: int, many_objects: bool = False) -> dict[str, object]:
    grid_objects = [
        {
            "x": 2,
            "y": 2,
            "type": "goal",
            "color": "green",
            "is_open": False,
            "is_locked": False,
            "can_pickup": False,
        }
    ]
    if many_objects:
        grid_objects.extend(
            [
                {
                    "x": 1 + index,
                    "y": 2,
                    "type": "key",
                    "color": "yellow",
                    "is_open": False,
                    "is_locked": False,
                    "can_pickup": True,
                }
                for index in range(1, 8)
            ]
        )

    return {
        "mission": "demo",
        "env_id": "MiniGrid-Custom-v0",
        "template": "custom",
        "env_mission": "demo",
        "task": {
            "template": "custom",
            "goal": {
                "kind": "sequence",
                "target": None,
                "text": "Pick up the key, unlock the matching door, and reach the goal.",
                "steps": [
                    {"kind": "pickup", "target": "key", "object_type": "key"},
                    {"kind": "unlock", "target": "door", "object_type": "door"},
                    {"kind": "reach_goal", "target": "goal", "object_type": "goal"},
                ],
            },
        },
        "inventory": [],
        "carrying": None,
        "agent_position": (1, 1),
        "direction": 0,
        "step_count": step_count,
        "grid_width": 4,
        "grid_height": 4,
        "grid_cells": [
            [{"type": "wall"}, {"type": "wall"}, {"type": "wall"}, {"type": "wall"}],
            [{"type": "wall"}, None, None, {"type": "wall"}],
            [{"type": "wall"}, None, {"type": "goal"}, {"type": "wall"}],
            [{"type": "wall"}, {"type": "wall"}, {"type": "wall"}, {"type": "wall"}],
        ],
        "grid_objects": grid_objects,
        "front_position": (2, 1),
        "front_cell": {
            "type": "wall",
            "color": None,
            "is_open": False,
            "is_locked": False,
            "can_pickup": False,
        },
    }

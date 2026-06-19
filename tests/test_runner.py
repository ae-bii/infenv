from __future__ import annotations

from pathlib import Path

from infenv.env import InfEnv
from infenv.generator import generate_scene
from infenv.parser import parse_prompt
from infenv.policies import RandomPolicy
from infenv.policies import ScriptedPolicy
from infenv.runner import PolicyRunner


def test_policy_runner_produces_trace_and_saves_artifacts(tmp_path: Path) -> None:
    scene = generate_scene(
        parse_prompt(
            "make a two-room warehouse with a red key, red locked door, and can on table. Goal: pick up the can.",
            seed=2,
        )
    )
    env = InfEnv(scene, obs_mode="symbolic", reward_mode="sparse", max_steps=50)
    runner = PolicyRunner(env, ScriptedPolicy(), max_steps=50, save_frames=True, save_dir=tmp_path)

    result = runner.run()

    assert result["success"] is True
    assert result["trace"]
    assert result["trace"][-1]["success"] is True
    assert {
        "new_events",
        "events",
        "verifier_events",
        "new_verifier_events",
        "action",
        "reward",
        "success",
        "agent_position",
        "inventory",
        "terminated",
        "truncated",
    }.issubset(result["trace"][-1].keys())
    assert (tmp_path / "trace.json").exists()
    assert (tmp_path / "frames").exists()
    assert any((tmp_path / "frames").glob("*.png"))
    assert result["final_info"]["success"] is True


def test_policy_runner_stops_on_timeout() -> None:
    scene = generate_scene(
        parse_prompt(
            "make a two-room warehouse with a red key, red locked door, and can on table. Goal: pick up the can.",
            seed=2,
        )
    )
    env = InfEnv(scene, obs_mode="symbolic", reward_mode="sparse", max_steps=1)
    runner = PolicyRunner(env, RandomPolicy(seed=0), max_steps=1)

    result = runner.run()

    assert result["steps"] == 1
    assert result["trace"][-1]["truncated"] is True
    assert result["success"] is False

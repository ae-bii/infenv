from __future__ import annotations

from infenv.env import InfEnv
from infenv.generator import generate_scene
from infenv.parser import parse_prompt
from infenv.policies import ScriptedPolicy


def test_scripted_policy_solves_a_known_environment() -> None:
    scene = generate_scene(
        parse_prompt(
            "make a two-room warehouse with a red key, red locked door, and can on table. Goal: pick up the can.",
            seed=2,
        )
    )
    assert scene.goal is not None
    env = InfEnv(scene, obs_mode="symbolic", reward_mode="sparse", max_steps=50)
    observation, _ = env.reset(seed=2)

    policy = ScriptedPolicy()
    policy.reset({"scene": scene, "goal": scene.goal.model_dump()})

    terminated = False
    truncated = False
    info: dict[str, object] = {}

    for _ in range(50):
        action = policy.act(observation)
        observation, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break

    assert terminated is True
    assert truncated is False
    assert info["success"] is True

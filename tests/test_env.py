from __future__ import annotations

from infenv.cli import main
from infenv.env import InfEnv
from infenv.generator import generate_scene
from infenv.parser import parse_prompt
from infenv.world import Action


def test_infenv_reset_and_step_match_gymnasium_shape() -> None:
    scene = generate_scene(
        parse_prompt(
            "make a two-room warehouse with a red key, red locked door, and can on table. Goal: pick up the can.",
            seed=2,
        )
    )
    env = InfEnv(scene, obs_mode="symbolic", reward_mode="sparse", max_steps=5)

    observation, info = env.reset(seed=2)
    step_observation, reward, terminated, truncated, step_info = env.step(Action.WAIT)

    assert isinstance(observation, dict)
    assert isinstance(step_observation, dict)
    assert reward in {0.0, 1.0}
    assert terminated is False
    assert truncated is False
    assert info["step_count"] == 0
    assert step_info["step_count"] == 1


def test_run_cli_random_policy_terminates_cleanly(capsys) -> None:
    exit_code = main(
        [
            "run",
            "--prompt",
            "make a two-room warehouse with a red key, red locked door, and can on table. Goal: pick up the can.",
            "--policy",
            "random",
            "--seed",
            "2",
            "--max-steps",
            "25",
        ]
    )

    output = capsys.readouterr().out

    assert exit_code == 0
    assert "policy: random" in output
    assert "steps:" in output
    assert "success:" in output

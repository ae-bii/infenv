from __future__ import annotations

import numpy as np

from infenv.cli import main
from infenv.env import InfEnv
from infenv.generator import generate_scene
from infenv.observations import GRID_CHANNELS
from infenv.parser import parse_prompt
from infenv.renderer import HumanViewer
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
    assert step_info["events"]
    assert step_info["new_events"] == ["wait"]
    assert step_info["verifier_events"]
    assert "entered_room:room_1" in step_info["new_verifier_events"]
    assert "verifier" in step_info


def test_infenv_render_human_tracks_the_live_world(monkeypatch) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    scene = generate_scene(
        parse_prompt(
            "make a two-room warehouse with a red key, red locked door, and can on table. Goal: pick up the can.",
            seed=2,
        )
    )
    env = InfEnv(scene, obs_mode="symbolic", reward_mode="sparse", max_steps=5)

    viewer = env.render("human")
    assert isinstance(viewer, HumanViewer)
    assert viewer.world is env.world

    env.reset(seed=2)

    assert viewer.world is env.world
    env.close()


def test_infenv_supports_grid_rgb_and_multimodal_observations() -> None:
    scene = generate_scene(
        parse_prompt(
            "generate a maze with a blue key, a locked blue door, and a goal tile behind the door.",
            seed=2,
        )
    )

    grid_env = InfEnv(scene, obs_mode="grid")
    grid_obs, _ = grid_env.reset()
    rgb_env = InfEnv(scene, obs_mode="rgb")
    rgb_obs, _ = rgb_env.reset()
    multimodal_env = InfEnv(scene, obs_mode="multimodal")
    multimodal_obs, _ = multimodal_env.reset()

    assert grid_obs.shape[0] == scene.height
    assert grid_obs.shape[1] == scene.width
    assert isinstance(rgb_obs, np.ndarray)
    assert rgb_obs.shape[2] == 3
    assert grid_obs.shape[2] == len(GRID_CHANNELS)
    assert "goal_text" in multimodal_obs
    assert "rgb" in multimodal_obs
    assert "symbolic" in multimodal_obs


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

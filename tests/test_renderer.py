from __future__ import annotations

import os

import numpy as np

from infenv.cli import main
from infenv.generator import generate_scene
from infenv.parser import parse_prompt
from infenv.schema import AgentSpec
from infenv.schema import GoalSpec
from infenv.schema import ObjectSpec
from infenv.schema import RoomSpec
from infenv.schema import SceneSpec
from infenv.renderer import play_scene
from infenv.renderer import render_frame
from infenv.renderer import HUD_HEIGHT
from infenv.renderer import TILE
from infenv.world import World


def test_play_scene_headless_smoke() -> None:
    scene = generate_scene(
        parse_prompt(
            "make a warehouse with a box and a yellow goal zone. Goal: place the box on the goal zone.",
            seed=4,
        )
    )

    result = play_scene(scene, prompt="headless smoke test", headless=True, max_frames=1)

    assert result.steps == 0
    assert isinstance(result.events, list)


def test_play_cli_headless_smoke() -> None:
    os.environ["SDL_VIDEODRIVER"] = "dummy"

    exit_code = main(
        [
            "play",
            "--prompt",
            "make a two-room warehouse with a red locked door, red key, and can on table. Goal: pick up the can.",
            "--seed",
            "2",
            "--headless",
            "--max-frames",
            "1",
        ]
    )

    assert exit_code == 0


def test_play_cli_supports_render_and_save_dir(tmp_path) -> None:
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    save_dir = tmp_path / "play_artifacts"

    exit_code = main(
        [
            "play",
            "--prompt",
            "make a warehouse with a box and a yellow goal zone. Goal: place the box on the goal zone.",
            "--seed",
            "4",
            "--headless",
            "--max-frames",
            "1",
            "--render",
            "--save-dir",
            str(save_dir),
        ]
    )

    assert exit_code == 0
    assert (save_dir / "spec.json").exists()
    assert (save_dir / "preview.png").exists()


def test_render_frame_can_be_called_repeatedly(monkeypatch) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    scene = generate_scene(
        parse_prompt(
            "make a warehouse with a box and a yellow goal zone. Goal: place the box on the goal zone.",
            seed=4,
        )
    )
    world = World(scene)

    for _ in range(100):
        frame = render_frame(world, prompt="repeated render smoke test")

    assert frame.shape[2] == 3


def test_render_frame_draws_phase11_objects(monkeypatch) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    scene = SceneSpec(
        name="phase11_render_scene",
        seed=0,
        width=12,
        height=10,
        theme="warehouse",
        rooms=[RoomSpec(id="room_1", rect=(1, 1, 10, 8))],
        objects=[
            ObjectSpec(id="ball_1", type="ball", position=(2, 2), color="red", pickup=True),
            ObjectSpec(id="lava_1", type="lava", position=(3, 2)),
            ObjectSpec(id="water_1", type="water", position=(4, 2)),
            ObjectSpec(id="bridge_1", type="bridge", position=(5, 2)),
            ObjectSpec(
                id="moving_obstacle_1",
                type="moving_obstacle",
                position=(6, 2),
                state={"velocity": [1, 0]},
            ),
            ObjectSpec(id="distractor_1", type="distractor", position=(7, 2)),
            ObjectSpec(id="box_closed_1", type="box", position=(2, 4)),
            ObjectSpec(id="box_open_1", type="box", position=(4, 4), state={"open": True}),
            ObjectSpec(id="goal_1", type="goal", position=(8, 4)),
        ],
        agent=AgentSpec(position=(2, 6), inventory=[]),
        goal=GoalSpec(type="goto_object", target="goal_1"),
    )

    world = World(scene)
    frame = render_frame(world, prompt="phase 11 render regression")

    floor_pixel = frame[2 * TILE + TILE // 2, 9 * TILE + TILE // 2]
    sampled_pixels = [
        frame[2 * TILE + TILE // 2, 2 * TILE + TILE // 2],
        frame[2 * TILE + TILE // 2, 3 * TILE + TILE // 2],
        frame[2 * TILE + TILE // 2, 4 * TILE + TILE // 2],
        frame[2 * TILE + TILE // 2, 5 * TILE + TILE // 2],
        frame[2 * TILE + TILE // 2, 6 * TILE + TILE // 2],
        frame[2 * TILE + TILE // 2, 7 * TILE + TILE // 2],
        frame[4 * TILE + TILE // 2, 2 * TILE + TILE // 2],
        frame[4 * TILE + 5, 4 * TILE + 5],
    ]

    assert frame.shape[2] == 3
    assert frame.shape[0] == scene.height * TILE + HUD_HEIGHT
    assert any(not np.array_equal(pixel, floor_pixel) for pixel in sampled_pixels)
    assert not np.array_equal(sampled_pixels[0], floor_pixel)
    assert not np.array_equal(sampled_pixels[-1], floor_pixel)

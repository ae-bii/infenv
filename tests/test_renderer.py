from __future__ import annotations

import os

from infenv.cli import main
from infenv.generator import generate_scene
from infenv.parser import parse_prompt
from infenv.renderer import play_scene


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

from __future__ import annotations

import json
from pathlib import Path

from infenv.agent import solve_scene
from infenv.cli import main
from infenv.generator import generate_scene
from infenv.parser import parse_prompt


def test_solver_handles_pickup_behind_locked_door() -> None:
    scene = generate_scene(
        parse_prompt(
            "make a two-room warehouse with a red locked door, a red key in the first room, "
            "and a can on a table in the second room. Goal: pick up the can.",
            seed=3,
        )
    )

    result = solve_scene(scene)

    assert result.success is True
    assert "picked_up:key_red_1" in result.events
    assert any(event.startswith("unlocked:door_red_1") for event in result.events)
    assert any(event.startswith("picked_up:can_1") for event in result.events)


def test_solver_handles_reach_goal_behind_locked_door() -> None:
    scene = generate_scene(
        parse_prompt(
            "generate a maze with a blue key, a locked blue door, and a goal tile behind the door.",
            seed=2,
        )
    )

    result = solve_scene(scene)

    assert result.success is True
    assert any(event.startswith("picked_up:key_blue_1") for event in result.events)
    assert any(event.startswith("opened:door_blue_1") for event in result.events)
    assert "goal_success" in result.events


def test_solver_fails_cleanly_when_no_key_exists() -> None:
    scene = generate_scene(
        parse_prompt(
            "make a two-room warehouse with a red locked door and a can in the second room. Goal: pick up the can.",
            seed=5,
        )
    )
    scene = scene.model_copy(
        update={"objects": [obj for obj in scene.objects if obj.type != "key"]}
    )

    result = solve_scene(scene, max_steps=200)

    assert result.success is False
    assert result.failure_reason is not None


def test_solver_handles_four_room_two_key_prompt() -> None:
    scene = generate_scene(
        parse_prompt(
            "make a four-room warehouse with a blue locked door, blue key, red locked door, "
            "red key and can on table. Goal: pick up the can.",
            seed=0,
        )
    )

    result = solve_scene(scene, max_steps=300)

    assert result.success is True
    assert any(event.startswith("unlocked:door_blue_1") for event in result.events)
    assert any(event.startswith("unlocked:door_red_2") for event in result.events)
    assert any(event.startswith("picked_up:can_1") for event in result.events)


def test_solver_handles_multi_lock_maze_prompt() -> None:
    scene = generate_scene(
        parse_prompt(
            "make a four-room maze with a blue locked door, blue key, red locked door, "
            "red key and can on table. Goal: pick up the can.",
            seed=2,
        )
    )

    result = solve_scene(scene, max_steps=400)

    assert result.success is True
    assert any(event.startswith("unlocked:door_blue_1") for event in result.events)
    assert any(event.startswith("picked_up:can_1") for event in result.events)


def test_solve_cli_json_output(capsys) -> None:
    exit_code = main(
        [
            "solve",
            "--prompt",
            "two-room warehouse with red locked door, red key, and can on table. Goal: pick up the can.",
            "--seed",
            "2",
            "--json",
        ]
    )

    output = capsys.readouterr().out
    payload = json.loads(output)

    assert exit_code == 0
    assert payload["success"] is True
    assert payload["steps"] > 0


def test_solve_cli_supports_render_and_save_dir(tmp_path: Path, capsys) -> None:
    save_dir = tmp_path / "solve_artifacts"

    exit_code = main(
        [
            "solve",
            "--prompt",
            "two-room warehouse with red locked door, red key, and can on table. Goal: pick up the can.",
            "--seed",
            "2",
            "--render",
            "--save-dir",
            str(save_dir),
        ]
    )

    output = capsys.readouterr().out

    assert exit_code == 0
    assert "SUCCESS" in output
    assert f"spec: {save_dir / 'spec.json'}" in output
    assert f"preview: {save_dir / 'preview.png'}" in output
    assert (save_dir / "spec.json").exists()
    assert (save_dir / "preview.png").exists()

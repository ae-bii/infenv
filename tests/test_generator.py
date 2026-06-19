from __future__ import annotations

import json
from pathlib import Path

from infenv.cli import main
from infenv.generator import generate_scene
from infenv.parser import parse_prompt
from infenv.schema import EntityType, GoalType


def test_generate_scene_places_key_before_locked_door_for_room_graph() -> None:
    request = parse_prompt(
        "make a two-room warehouse with a red locked door, a red key in the first room, "
        "and a can on a table in the second room. Goal: pick up the can.",
        seed=3,
    )

    scene = generate_scene(request)

    assert len(scene.rooms) == 2
    assert scene.doors[0].locked is True
    assert scene.doors[0].color == "red"
    assert scene.agent.position[0] < scene.doors[0].position[0]
    assert (
        next(obj for obj in scene.objects if obj.type == EntityType.KEY).position[0]
        < scene.doors[0].position[0]
    )
    assert (
        next(obj for obj in scene.objects if obj.type == EntityType.CAN).position[0]
        > scene.doors[0].position[0]
    )
    assert scene.goal.type == GoalType.PICKUP


def test_generate_scene_places_goal_behind_locked_door_in_maze() -> None:
    request = parse_prompt(
        "generate a maze with a blue key, a locked blue door, and a goal tile behind the door.",
        seed=5,
    )

    scene = generate_scene(request)
    goal = next(obj for obj in scene.objects if obj.type == EntityType.GOAL)

    assert scene.doors[0].locked is True
    assert scene.doors[0].color == "blue"
    assert goal.position[0] >= scene.doors[0].position[0]
    assert scene.goal.type == GoalType.REACH_GOAL


def test_generate_scene_creates_goal_object_for_place_object_task() -> None:
    request = parse_prompt(
        "create a three-room lab with a green key, locked green door, and a box "
        "that must be moved to a goal tile.",
        seed=2,
    )

    scene = generate_scene(request)

    assert any(obj.type == EntityType.GOAL for obj in scene.objects)
    assert any(obj.type == EntityType.BOX for obj in scene.objects)
    assert scene.goal.type == GoalType.PLACE_OBJECT
    assert scene.goal.required_item is not None


def test_generate_cli_writes_latest_outputs(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)

    exit_code = main(
        [
            "generate",
            "--prompt",
            "two-room warehouse with red key and red locked door and can on table",
            "--seed",
            "3",
        ]
    )

    spec_path = tmp_path / "outputs" / "latest" / "spec.json"
    preview_path = tmp_path / "outputs" / "latest" / "preview.png"

    assert exit_code == 0
    assert spec_path.exists()
    assert preview_path.exists()
    payload = json.loads(spec_path.read_text(encoding="utf-8"))
    assert payload["seed"] == 3


def test_generate_cli_supports_json_render_and_save_dir(tmp_path: Path, capsys) -> None:
    save_dir = tmp_path / "artifacts"

    exit_code = main(
        [
            "generate",
            "--prompt",
            "make a warehouse with a box. Goal: pick up the box.",
            "--seed",
            "4",
            "--json",
            "--render",
            "--save-dir",
            str(save_dir),
        ]
    )

    output = capsys.readouterr().out
    lines = output.splitlines()
    payload = json.loads("\n".join(lines[:-2]))

    assert exit_code == 0
    assert payload["seed"] == 4
    assert lines[-2] == f"spec: {save_dir / 'spec.json'}"
    assert lines[-1] == f"preview: {save_dir / 'preview.png'}"
    assert (save_dir / "spec.json").exists()
    assert (save_dir / "preview.png").exists()

from __future__ import annotations

import json
from pathlib import Path

from infenv.cli import main
from infenv.generator import generate_scene
from infenv.parser import parse_prompt
from infenv.registry import list_templates
from infenv.schema import EntityType, GoalType
from infenv.validator import validate_scene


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
    assert scene.goal is not None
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
    assert scene.goal is not None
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
    assert scene.goal is not None
    assert scene.goal.type == GoalType.PLACE_OBJECT
    assert scene.goal.required_item is not None


def test_generate_scene_places_key_before_door_in_three_room_lab() -> None:
    request = parse_prompt(
        "create a three-room lab with a green key, a locked green door, "
        "and a box behind the door. Goal: pick up the box.",
        seed=0,
    )

    scene = generate_scene(request)
    key = next(obj for obj in scene.objects if obj.type == EntityType.KEY)
    door = scene.doors[0]
    box = next(obj for obj in scene.objects if obj.type == EntityType.BOX)

    assert key.position[0] < door.position[0]
    assert box.position[0] > door.position[0]


def test_generate_scene_supports_multi_lock_progression() -> None:
    request = parse_prompt(
        "make a four-room warehouse with a blue locked door, blue key, red locked door, "
        "red key and can on table. Goal: pick up the can.",
        seed=0,
    )

    scene = generate_scene(request)
    blue_key = next(obj for obj in scene.objects if obj.id.startswith("key_blue"))
    red_key = next(obj for obj in scene.objects if obj.id.startswith("key_red"))
    can = next(obj for obj in scene.objects if obj.type == EntityType.CAN)
    table = next(obj for obj in scene.objects if obj.id == can.on)

    assert scene.doors[0].color == "blue"
    assert scene.doors[1].color == "red"
    assert blue_key.position[0] < scene.doors[0].position[0]
    assert red_key.position[0] >= scene.doors[0].position[0]
    assert can.on == table.id


def test_generate_scene_supports_multi_lock_maze_prompt() -> None:
    request = parse_prompt(
        "make a four-room maze with a blue locked door, blue key, red locked door, "
        "red key and can on table. Goal: pick up the can.",
        seed=2,
    )

    scene = generate_scene(request)
    blue_key = next(obj for obj in scene.objects if obj.id.startswith("key_blue"))
    red_key = next(obj for obj in scene.objects if obj.id.startswith("key_red"))
    can = next(obj for obj in scene.objects if obj.type == EntityType.CAN)

    assert len(scene.doors) >= 2
    assert scene.doors[0].color == "blue"
    assert scene.doors[1].color == "red"
    assert blue_key.position != red_key.position
    assert can.on is not None


def test_generate_scene_supports_plural_maze_doors_and_keys() -> None:
    request = parse_prompt(
        "make a maze. there should be three doors and three keys with 3 different colors "
        "respectively. goal tile is at the end of the maze",
        seed=2,
    )

    scene = generate_scene(request)
    keys = [obj for obj in scene.objects if obj.type == EntityType.KEY]

    assert len(scene.doors) == 3
    assert [door.color for door in scene.doors] == ["red", "blue", "green"]
    assert len(keys) == 3
    assert [str(key.color) for key in keys] == ["red", "blue", "green"]
    assert scene.goal is not None
    assert scene.goal.type == GoalType.REACH_GOAL


def test_generate_scene_places_maze_goal_and_table_on_distinct_tiles() -> None:
    request = parse_prompt(
        "make a warehouse with a maze inside. there should be three doors and three keys "
        "with 3 different colors respectively. goal is to reach cup on table at the end "
        "of the maze",
        seed=2,
    )

    scene = generate_scene(request)
    goal = next(obj for obj in scene.objects if obj.type == EntityType.GOAL)
    table = next(obj for obj in scene.objects if obj.type == EntityType.TABLE)
    cup = next(obj for obj in scene.objects if obj.type == EntityType.CAN)

    assert validate_scene(scene).valid is True
    assert goal.position != table.position
    assert cup.on == table.id
    assert cup.position == table.position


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


def test_list_templates_cli_prints_registered_names(capsys) -> None:
    exit_code = main(["list-templates"])

    output = capsys.readouterr().out.splitlines()

    assert exit_code == 0
    assert output == list(list_templates())


def test_generate_cli_supports_explicit_template_mode(tmp_path: Path, capsys) -> None:
    save_dir = tmp_path / "template_generate"

    exit_code = main(
        [
            "generate",
            "--template",
            "door_key",
            "--seed",
            "2",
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
    assert payload["goal_expr"]["kind"] == "sequence"
    assert lines[-2] == f"spec: {save_dir / 'spec.json'}"
    assert lines[-1] == f"preview: {save_dir / 'preview.png'}"
    assert (save_dir / "spec.json").exists()
    assert (save_dir / "preview.png").exists()


def test_generate_cli_infers_template_from_prompt(tmp_path: Path, capsys) -> None:
    save_dir = tmp_path / "inferred_template_generate"

    exit_code = main(
        [
            "generate",
            "--prompt",
            "door key task with a red locked door, a red key, and a goal behind the door.",
            "--seed",
            "2",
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
    assert payload["goal_expr"]["kind"] == "sequence"
    assert lines[-2] == f"spec: {save_dir / 'spec.json'}"
    assert lines[-1] == f"preview: {save_dir / 'preview.png'}"


def test_generate_cli_template_overrides_prompt_inference(tmp_path: Path, capsys) -> None:
    save_dir = tmp_path / "overridden_template_generate"

    exit_code = main(
        [
            "generate",
            "--template",
            "door_key",
            "--prompt",
            "put the red ball next to the blue box.",
            "--seed",
            "2",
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
    assert payload["goal_expr"]["kind"] == "sequence"
    assert payload["goal_expr"]["children"][0]["predicate"] == "unlocked"
    assert payload["goal_expr"]["children"][1]["predicate"] == "reached"

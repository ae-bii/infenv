from __future__ import annotations

import json
from pathlib import Path

from infenv.cli import main
from infenv.generator import generate_scene
from infenv.parser import parse_prompt
from infenv.schema import EntityType, GoalSpec, GoalType, ObjectSpec
from infenv.validator import validate_scene


def test_validate_scene_accepts_generated_scene() -> None:
    request = parse_prompt(
        "make a two-room warehouse with a red locked door, a red key in the first room, "
        "and a can on a table in the second room. Goal: pick up the can.",
        seed=4,
    )

    report = validate_scene(generate_scene(request))

    assert report.valid is True
    assert all(check.passed for check in report.checks)


def test_validate_scene_accepts_three_room_lab_prompt() -> None:
    request = parse_prompt(
        "create a three-room lab with a green key, a locked green door, "
        "and a box behind the door. Goal: pick up the box.",
        seed=0,
    )

    report = validate_scene(generate_scene(request))

    assert report.valid is True


def test_validate_scene_accepts_multi_lock_maze_prompt() -> None:
    request = parse_prompt(
        "make a four-room maze with a blue locked door, blue key, red locked door, "
        "red key and can on table. Goal: pick up the can.",
        seed=2,
    )

    report = validate_scene(generate_scene(request))

    assert report.valid is True


def test_validate_scene_rejects_illegal_overlap() -> None:
    request = parse_prompt("make a warehouse with a box. Goal: pick up the box.", seed=1)
    scene = generate_scene(request)
    box = next(obj for obj in scene.objects if obj.type == "box")
    wall = ObjectSpec(id="wall_extra", type=EntityType.WALL, position=box.position)
    invalid_scene = scene.model_copy(update={"objects": [*scene.objects, wall]})

    report = validate_scene(invalid_scene)

    assert report.valid is False
    assert next(check for check in report.checks if check.name == "Collision").passed is False


def test_validate_scene_rejects_missing_key_for_locked_door() -> None:
    request = parse_prompt(
        "make a two-room warehouse with a red locked door, a red key in the first room, "
        "and a can on a table in the second room. Goal: pick up the can.",
        seed=4,
    )
    scene = generate_scene(request)
    invalid_scene = scene.model_copy(
        update={"objects": [obj for obj in scene.objects if obj.type != "key"]}
    )

    report = validate_scene(invalid_scene)
    reachability_check = next(check for check in report.checks if check.name == "Reachability")

    assert report.valid is False
    assert reachability_check.passed is False
    assert any("missing key" in message for message in reachability_check.messages)


def test_validate_scene_rejects_invalid_pickup_goal() -> None:
    request = parse_prompt("make a warehouse with a table. Goal: pick up the table.", seed=1)
    scene = generate_scene(request)
    invalid_scene = scene.model_copy(
        update={"goal": GoalSpec(type=GoalType.PICKUP, target="table_1")}
    )

    report = validate_scene(invalid_scene)

    assert report.valid is False
    objective_check = next(check for check in report.checks if check.name == "Objective")
    assert objective_check.passed is False


def test_validate_scene_rejects_unreachable_goal() -> None:
    request = parse_prompt(
        "generate a maze with a blue key, a locked blue door, and a goal tile behind the door.",
        seed=2,
    )
    scene = generate_scene(request)
    goal = next(obj for obj in scene.objects if obj.type == EntityType.GOAL)
    unreachable_goal = goal.model_copy(update={"position": (0, 0)})
    invalid_scene = scene.model_copy(
        update={
            "objects": [unreachable_goal if obj.id == goal.id else obj for obj in scene.objects]
        }
    )

    report = validate_scene(invalid_scene)
    reachability_check = next(check for check in report.checks if check.name == "Reachability")

    assert report.valid is False
    assert reachability_check.passed is False
    assert any("not reachable" in message for message in reachability_check.messages)


def test_validate_cli_prints_valid_report(tmp_path: Path, capsys) -> None:
    request = parse_prompt(
        "generate a maze with a blue key, a locked blue door, and a goal tile behind the door.",
        seed=2,
    )
    scene = generate_scene(request)
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(scene.model_dump_json(indent=2), encoding="utf-8")

    exit_code = main(["validate", str(spec_path)])
    output = capsys.readouterr().out

    assert exit_code == 0
    assert "VALID" in output
    assert "Reachability: passed" in output
    assert "Objective: passed" in output


def test_validate_cli_supports_json_output(tmp_path: Path, capsys) -> None:
    request = parse_prompt(
        "make a two-room warehouse with a red locked door, a red key in the first room, "
        "and a can on a table in the second room. Goal: pick up the can.",
        seed=4,
    )
    scene = generate_scene(request)
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(scene.model_dump_json(indent=2), encoding="utf-8")

    exit_code = main(["validate", str(spec_path), "--json"])
    payload = json.loads(capsys.readouterr().out)

    assert exit_code == 0
    assert payload["valid"] is True
    assert len(payload["checks"]) >= 7
    assert {check["name"] for check in payload["checks"]} >= {
        "Schema",
        "Registry",
        "Bounds",
        "Collision",
        "Reachability",
        "Objective",
        "Solvability",
    }

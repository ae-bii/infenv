from __future__ import annotations

import json

from infenv.cli import main
from infenv.parser import parse_prompt


def test_parse_prompt_handles_two_room_warehouse_prompt() -> None:
    request = parse_prompt(
        "make a two-room warehouse with a red locked door, a red key in the first room, "
        "and a can on a table in the second room. Goal: pick up the can.",
        seed=7,
    )

    assert request.family == "warehouse"
    assert request.num_rooms == 2
    assert request.locked_doors[0].color == "red"
    assert any(obj.type == "key" and obj.color == "red" for obj in request.objects)
    assert any(obj.type == "can" and obj.on == "table" for obj in request.objects)
    assert request.goal.type == "pickup"
    assert request.goal.target_type == "can"
    assert request.seed == 7


def test_parse_prompt_handles_maze_goal_tile_prompt() -> None:
    request = parse_prompt(
        "generate a maze with a blue key, a locked blue door, and a goal tile behind the door."
    )

    assert request.family == "maze"
    assert request.width == 20
    assert request.height == 20
    assert request.locked_doors[0].color == "blue"
    assert any(obj.type == "key" and obj.color == "blue" for obj in request.objects)
    assert any(obj.type == "goal" for obj in request.objects)
    assert request.goal.type == "reach_goal"


def test_parse_prompt_defaults_ambiguous_pickup_prompt_sensibly() -> None:
    request = parse_prompt(
        "make a small apartment where the agent must pick up a cup from a table."
    )

    assert request.family == "rooms"
    assert request.theme == "apartment"
    assert request.width == 16
    assert request.height == 12
    assert any(obj.type == "can" for obj in request.objects)
    assert any(obj.type == "table" for obj in request.objects)
    assert request.goal.type == "pickup"
    assert request.goal.target_type == "can"


def test_parse_prompt_handles_place_object_goal() -> None:
    request = parse_prompt(
        "create a three-room lab with a green key, locked green door, and a box "
        "that must be moved to a goal tile."
    )

    assert request.num_rooms == 3
    assert request.theme == "lab"
    assert request.locked_doors[0].color == "green"
    assert any(obj.type == "box" for obj in request.objects)
    assert any(obj.type == "goal" for obj in request.objects)
    assert request.goal.type == "place_object"
    assert request.goal.required_item_type == "box"


def test_parse_cli_prints_json(capsys) -> None:
    exit_code = main(["parse", "--prompt", "two-room warehouse with red locked door and red key"])

    captured = capsys.readouterr()
    payload = json.loads(captured.out)

    assert exit_code == 0
    assert payload["family"] == "warehouse"
    assert payload["num_rooms"] == 2
    assert payload["locked_doors"][0]["color"] == "red"

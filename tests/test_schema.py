from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from infenv.schema import Color, EntityType, GoalType, SceneSpec


def make_valid_spec() -> dict[str, Any]:
    return {
        "name": "two_room_key_door_can",
        "seed": 42,
        "width": 24,
        "height": 16,
        "theme": "warehouse",
        "rooms": [
            {"id": "room_a", "rect": [1, 1, 10, 14]},
            {"id": "room_b", "rect": [13, 1, 10, 14]},
        ],
        "doors": [
            {
                "id": "door_red",
                "position": [12, 8],
                "color": "red",
                "locked": True,
                "connects": ["room_a", "room_b"],
            }
        ],
        "objects": [
            {"id": "key_red", "type": "key", "color": "red", "position": [4, 8]},
            {"id": "table_1", "type": "table", "position": [18, 7]},
            {
                "id": "can_1",
                "type": "can",
                "position": [18, 7],
                "on": "table_1",
                "pickup": True,
            },
        ],
        "agent": {"position": [3, 8], "inventory": []},
        "goal": {"type": "pickup", "target": "can_1"},
    }


def test_scene_spec_accepts_valid_payload() -> None:
    spec = SceneSpec.model_validate(make_valid_spec())

    assert spec.theme == "warehouse"
    assert spec.doors[0].color == Color.RED
    assert spec.objects[0].type == EntityType.KEY
    assert spec.objects[0].pickup is True
    assert spec.goal is not None
    assert spec.goal.type == GoalType.PICKUP


def test_scene_spec_rejects_unknown_object_type() -> None:
    payload = make_valid_spec()
    payload["objects"][0]["type"] = "cup"  # type: ignore[index]

    with pytest.raises(ValidationError, match="type"):
        SceneSpec.model_validate(payload)


def test_scene_spec_accepts_open_color_strings_and_registry_defaults() -> None:
    payload = make_valid_spec()
    payload["doors"][0]["color"] = "Purple"  # type: ignore[index]
    payload["objects"][0]["color"] = "Purple"  # type: ignore[index]
    payload["objects"][2].pop("pickup")  # type: ignore[index]
    payload["objects"].append(
        {"id": "ball_1", "type": "ball", "position": [6, 6], "color": "Orange"}
    )

    spec = SceneSpec.model_validate(payload)
    key = next(obj for obj in spec.objects if obj.id == "key_red")
    ball = next(obj for obj in spec.objects if obj.id == "ball_1")

    assert spec.doors[0].color == "purple"
    assert key.color == "purple"
    assert spec.objects[2].pickup is True
    assert ball.color == "orange"
    assert ball.pickup is True


def test_scene_spec_rejects_unknown_door_room_reference() -> None:
    payload = make_valid_spec()
    payload["doors"][0]["connects"] = ["room_a", "room_missing"]  # type: ignore[index]

    with pytest.raises(ValidationError, match="unknown rooms"):
        SceneSpec.model_validate(payload)


def test_scene_spec_rejects_out_of_bounds_positions() -> None:
    payload = make_valid_spec()
    payload["agent"]["position"] = [99, 99]  # type: ignore[index]

    with pytest.raises(ValidationError, match="out of bounds"):
        SceneSpec.model_validate(payload)


def test_goto_position_goal_requires_position() -> None:
    payload = make_valid_spec()
    payload["goal"] = {"type": "goto_position"}

    with pytest.raises(ValidationError, match="requires a position"):
        SceneSpec.model_validate(payload)


def test_place_object_goal_requires_item_and_target() -> None:
    payload = make_valid_spec()
    payload["goal"] = {"type": "place_object", "target": "table_1"}

    with pytest.raises(ValidationError, match="required_item"):
        SceneSpec.model_validate(payload)

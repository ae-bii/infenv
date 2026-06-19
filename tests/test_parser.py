from __future__ import annotations

import json
from typing import Any

from infenv.cli import main
from infenv import parser
from infenv.parser import TaskRequest
from infenv.parser import parse_prompt, parse_prompt_with_llm
from infenv.parser import parse_task_request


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


def test_parse_prompt_handles_goal_tile_at_end_of_maze_prompt() -> None:
    request = parse_prompt(
        "make a warehouse with a maze inside. there should be three doors and three keys "
        "with 3 different colors respectively. goal tile is at the end of the maze"
    )

    assert request.goal.type == "reach_goal"
    assert request.goal.target == "goal"
    assert any(obj.type == "goal" for obj in request.objects)


def test_parse_prompt_handles_plural_maze_doors_and_keys() -> None:
    request = parse_prompt(
        "make a maze. there should be three doors and three keys with 3 different colors "
        "respectively. goal tile is at the end of the maze"
    )

    assert request.family == "maze"
    assert [door.color for door in request.locked_doors] == ["red", "blue", "green"]
    assert [obj.color for obj in request.objects if obj.type == "key"] == [
        "red",
        "blue",
        "green",
    ]
    assert request.goal.type == "reach_goal"


def test_parse_prompt_handles_extended_color_palette() -> None:
    request = parse_prompt(
        "make a warehouse with a purple key, a purple locked door, and a can on a table."
    )

    assert request.locked_doors[0].color == "purple"
    assert any(obj.type == "key" and obj.color == "purple" for obj in request.objects)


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


def test_parse_prompt_handles_on_table_without_article() -> None:
    request = parse_prompt("make a warehouse with a can on table. Goal: pick up the can.")

    can = next(obj for obj in request.objects if obj.type == "can")

    assert can.on == "table"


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


def test_parse_task_request_maps_legacy_prompt_to_goal_expr() -> None:
    request = parse_task_request(
        "make a warehouse with a red locked door, a red key in the first room, "
        "and a can on a table. Goal: pick up the can.",
        seed=7,
    )

    assert isinstance(request, TaskRequest)
    assert request.template == "warehouse"
    assert request.mission.startswith("make a warehouse")
    assert request.colors == ["red"]
    assert set(request.object_types) == {"key", "can", "table"}
    assert request.goal_expr is not None
    assert request.goal_expr.kind == "predicate"
    assert request.goal_expr.predicate == "picked_up"
    assert request.goal_expr.args["object"] == "can"


def test_parse_task_request_infers_put_near_template() -> None:
    request = parse_task_request(
        "put the red ball next to the blue box.",
        seed=4,
    )

    assert request.template == "put_near"
    assert {"ball", "box"}.issubset(set(request.object_types))


def test_scene_request_to_task_request_round_trips_via_mission_prompt() -> None:
    prompt = (
        "make a warehouse with a red locked door, a red key in the first room, "
        "and a can on a table. Goal: pick up the can."
    )
    scene_request = parse_prompt(prompt, seed=7)

    task_request = scene_request.to_task_request(mission=prompt)
    round_tripped = task_request.to_scene_request()

    assert task_request.mission == prompt
    assert task_request.goal_expr is not None
    assert round_tripped.model_dump() == scene_request.model_dump()


def test_parse_cli_prints_json(capsys) -> None:
    exit_code = main(["parse", "--prompt", "two-room warehouse with red locked door and red key"])

    captured = capsys.readouterr()
    payload = json.loads(captured.out)

    assert exit_code == 0
    assert payload["family"] == "warehouse"
    assert payload["num_rooms"] == 2
    assert payload["locked_doors"][0]["color"] == "red"


def test_parse_prompt_llm_falls_back_without_env(monkeypatch) -> None:
    monkeypatch.delenv("INFENV_USE_LLM", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    request = parse_prompt_with_llm(
        "make a small apartment where the agent must pick up a cup from a table.",
        seed=9,
    )

    assert request.seed == 9
    assert request.goal.type == "pickup"
    assert request.theme == "apartment"


def test_parse_prompt_uses_llm_adapter_when_enabled(monkeypatch) -> None:
    monkeypatch.setenv("INFENV_USE_LLM", "1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    def fake_openai_parse_request(payload: dict[str, Any], api_key: str) -> dict[str, object]:
        assert api_key == "test-key"
        assert payload["model"] == parser.DEFAULT_LLM_MODEL
        assert payload["instructions"] == parser.LLM_PARSE_SYSTEM_PROMPT
        assert (
            payload["input"]
            == "seed=11\nprompt=generate a maze with a blue key, a locked blue door, and a goal tile behind the door."
        )
        return {
            "output_text": json.dumps(
                {
                    "family": "maze",
                    "width": 20,
                    "height": 20,
                    "num_rooms": 1,
                    "locked_doors": [
                        {
                            "color": "blue",
                            "locked": True,
                            "location_hint": "behind_door",
                        }
                    ],
                    "objects": [
                        {
                            "type": "key",
                            "color": "blue",
                            "location_hint": "any",
                            "on": None,
                            "pickup": True,
                        },
                        {
                            "type": "goal",
                            "color": None,
                            "location_hint": "behind_door",
                            "on": None,
                            "pickup": False,
                        },
                    ],
                    "goal": {
                        "type": "reach_goal",
                        "target": "goal",
                        "target_type": "goal",
                        "required_item_type": None,
                    },
                    "theme": "maze",
                    "difficulty": 3,
                    "seed": 123,
                }
            )
        }

    monkeypatch.setattr(parser, "_openai_parse_request", fake_openai_parse_request)

    request = parse_prompt(
        "generate a maze with a blue key, a locked blue door, and a goal tile behind the door.",
        seed=11,
    )

    assert request.family == "maze"
    assert request.goal.type == "reach_goal"
    assert request.seed == 11


def test_parse_task_request_uses_llm_adapter_when_enabled(monkeypatch) -> None:
    monkeypatch.setenv("INFENV_USE_LLM", "1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    prompt = (
        "make a door_key task with a blue locked door, a blue key, and pick up the key "
        "after opening the door"
    )

    def fake_openai_parse_request(payload: dict[str, Any], api_key: str) -> dict[str, object]:
        assert api_key == "test-key"
        assert payload["model"] == parser.DEFAULT_LLM_MODEL
        assert payload["instructions"] == parser.TASK_REQUEST_LLM_SYSTEM_PROMPT
        assert payload["input"] == f"seed=11\nprompt={prompt}"
        assert payload["text"]["format"]["schema"] == parser.TASK_REQUEST_JSON_SCHEMA
        return {
            "output_text": json.dumps(
                {
                    "template": "door_key",
                    "width": 8,
                    "height": 8,
                    "difficulty": 3,
                    "seed": 999,
                    "mission": "synthetic mission text",
                    "colors": ["blue", "chartreuse"],
                    "object_types": ["door", "key", "goal"],
                    "num_rooms": 2,
                    "num_objects": 3,
                    "num_distractors": 0,
                    "num_obstacles": 0,
                    "requires_key": True,
                    "has_locked_door": True,
                    "has_lava": False,
                    "has_dynamic_obstacles": False,
                    "partial_observability": False,
                    "memory": False,
                    "goal_expr": {
                        "kind": "sequence",
                        "children": [
                            {
                                "kind": "predicate",
                                "predicate": "unlocked",
                                "args": {"object": "blue_door_1"},
                            },
                            {
                                "kind": "predicate",
                                "predicate": "picked_up",
                                "args": {"object": "blue_key_1"},
                            },
                        ],
                    },
                }
            )
        }

    monkeypatch.setattr(parser, "_openai_parse_request", fake_openai_parse_request)

    request = parse_task_request(prompt, seed=11)

    assert request.template == "door_key"
    assert request.seed == 11
    assert request.mission == prompt
    assert request.colors == ["blue", "chartreuse"]
    assert request.goal_expr is not None
    assert request.goal_expr.kind == "sequence"
    assert request.goal_expr.children[0].predicate == "unlocked"
    assert request.goal_expr.children[1].predicate == "picked_up"


def test_parse_prompt_uses_configured_openai_base_url(monkeypatch) -> None:
    monkeypatch.setenv("INFENV_USE_LLM", "1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.com/v1")

    response_payload = {
        "output_text": json.dumps(
            {
                "family": "maze",
                "width": 20,
                "height": 20,
                "num_rooms": 1,
                "locked_doors": [
                    {
                        "color": "blue",
                        "locked": True,
                        "location_hint": "behind_door",
                    }
                ],
                "objects": [
                    {
                        "type": "key",
                        "color": "blue",
                        "location_hint": "any",
                        "on": None,
                        "pickup": True,
                    },
                    {
                        "type": "goal",
                        "color": None,
                        "location_hint": "behind_door",
                        "on": None,
                        "pickup": False,
                    },
                ],
                "goal": {
                    "type": "reach_goal",
                    "target": "goal",
                    "target_type": "goal",
                    "required_item_type": None,
                },
                "theme": "maze",
                "difficulty": 3,
                "seed": 123,
            }
        )
    }

    class FakeResponse:
        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, exc_type, exc, tb) -> bool:
            return False

        def read(self) -> bytes:
            return json.dumps(response_payload).encode("utf-8")

    def fake_urlopen(request, timeout=30):  # noqa: ANN001
        assert request.full_url == "https://example.com/v1/responses"
        return FakeResponse()

    monkeypatch.setattr(parser.urllib_request, "urlopen", fake_urlopen)

    request = parse_prompt(
        "generate a maze with a blue key, a locked blue door, and a goal tile behind the door.",
        seed=11,
    )

    assert request.family == "maze"
    assert request.goal.type == "reach_goal"
    assert request.seed == 11


def test_parse_prompt_uses_configured_openai_timeout(monkeypatch) -> None:
    monkeypatch.setenv("INFENV_USE_LLM", "1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_TIMEOUT_SECONDS", "12.5")

    def fake_openai_parse_request(payload: dict[str, Any], api_key: str) -> dict[str, object]:
        return {
            "output_text": json.dumps(
                {
                    "family": "rooms",
                    "width": 16,
                    "height": 12,
                    "num_rooms": 2,
                    "locked_doors": [],
                    "objects": [],
                    "goal": {
                        "type": "pickup",
                        "target": "can_1",
                        "target_type": "can",
                        "required_item_type": None,
                    },
                    "theme": "warehouse",
                    "difficulty": 1,
                    "seed": 7,
                }
            )
        }

    calls: dict[str, float] = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb) -> bool:
            return False

        def read(self) -> bytes:
            return json.dumps(fake_openai_parse_request({}, "")).encode("utf-8")

    def fake_urlopen(request, timeout=30):  # noqa: ANN001
        calls["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr(parser.urllib_request, "urlopen", fake_urlopen)

    parse_prompt_with_llm("make a warehouse with a can.", seed=7)

    assert calls["timeout"] == 12.5

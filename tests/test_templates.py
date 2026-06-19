from __future__ import annotations

from infenv.registry import TEMPLATE_NAMES
from infenv.registry import TEMPLATE_REGISTRY
from infenv.registry import get_template
from infenv.registry import list_templates
from infenv.templates import TemplateParams


def test_template_registry_contains_phase_three_names() -> None:
    assert TEMPLATE_NAMES == list_templates()
    assert set(TEMPLATE_REGISTRY) == {
        "empty",
        "door_key",
        "unlock",
        "unlock_pickup",
        "blocked_unlock_pickup",
        "key_corridor",
        "locked_room",
        "four_rooms",
        "multi_room",
        "goto_object",
        "goto_door",
        "fetch",
        "put_near",
        "red_blue_door",
        "lava_gap",
        "crossing",
        "dynamic_obstacles",
        "memory",
        "playground",
    }


def test_template_registry_returns_named_instances() -> None:
    empty = get_template("empty")
    door_key = get_template("door_key")

    assert empty is not None
    assert door_key is not None
    assert empty.name == "empty"
    assert door_key.name == "door_key"
    assert "door" in door_key.description


def test_template_params_defaults_match_registry_contract() -> None:
    params = TemplateParams()

    assert params.width == 8
    assert params.height == 8
    assert params.difficulty == 1
    assert params.colors == ("red", "blue", "green", "yellow")

from __future__ import annotations

from random import Random

from infenv.registry import TEMPLATE_NAMES
from infenv.registry import TEMPLATE_REGISTRY
from infenv.registry import get_template
from infenv.registry import list_templates
from infenv.parser import TaskRequest
from infenv.templates import TemplateParams
from infenv.validator import validate_scene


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


def test_wave1_templates_generate_valid_scenes() -> None:
    door_key = get_template("door_key")
    put_near = get_template("put_near")

    assert door_key is not None
    assert put_near is not None

    door_key_scene = door_key.generate(
        _task_request(
            template="door_key",
            mission="door key task",
            colors=["red", "blue"],
            object_types=["key", "goal"],
            difficulty=2,
            seed=7,
        ),
        Random(7),
    )
    put_near_scene = put_near.generate(
        _task_request(
            template="put_near",
            mission="put the red ball next to the blue box",
            colors=["red", "blue"],
            object_types=["ball", "box"],
            difficulty=2,
            seed=11,
        ),
        Random(11),
    )

    assert validate_scene(door_key_scene).valid
    assert validate_scene(put_near_scene).valid
    assert door_key_scene.goal_expr is not None
    assert put_near_scene.goal_expr is not None


def _task_request(
    *,
    template: str,
    mission: str,
    colors: list[str],
    object_types: list[str],
    difficulty: int,
    seed: int,
) -> TaskRequest:
    return TaskRequest(
        template=template,
        width=8,
        height=8,
        difficulty=difficulty,
        seed=seed,
        mission=mission,
        colors=colors,
        object_types=object_types,
        num_rooms=None,
        num_objects=None,
        num_distractors=0,
        num_obstacles=0,
        requires_key=False,
        has_locked_door=False,
        has_lava=False,
        has_dynamic_obstacles=False,
        partial_observability=False,
        memory=False,
        goal_expr=None,
    )

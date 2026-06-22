from __future__ import annotations

import pytest

from infenv.compiler import choose_env_id, compile_task
from infenv.specs import TaskSpec


def test_choose_env_id_prefers_size_token() -> None:
    env_id = choose_env_id(
        (
            "MiniGrid-DoorKey-5x5-v0",
            "MiniGrid-DoorKey-8x8-v0",
            "MiniGrid-DoorKey-16x16-v0",
        ),
        difficulty=1,
        size=8,
    )

    assert env_id == "MiniGrid-DoorKey-8x8-v0"


def test_compile_task_uses_catalog_env_id() -> None:
    task = TaskSpec(
        prompt="make a door key task",
        mission="make a door key task",
        template="door_key",
        size=8,
    )
    resolved = compile_task(task)

    assert resolved.env_id == "MiniGrid-DoorKey-8x8-v0"
    assert resolved.task.template == "door_key"


def test_compile_task_normalizes_template_aliases() -> None:
    task = TaskSpec(
        prompt="make a door key task",
        mission="make a door key task",
        template="DoorKey",
        size=8,
    )
    resolved = compile_task(task)

    assert resolved.env_id == "MiniGrid-DoorKey-8x8-v0"
    assert resolved.task.template == "door_key"


def test_compile_task_builds_custom_scene_for_obstructed_maze() -> None:
    task = TaskSpec(
        prompt="Make an obstructed maze",
        mission="Make an obstructed maze",
        template="custom",
        use_custom_layout=True,
        custom_layout_hint="Make an obstructed maze",
    )

    resolved = compile_task(task)

    assert resolved.env_id == "MiniGrid-Custom-v0"
    assert resolved.template == "custom"
    assert resolved.scene is not None
    assert any(obj["type"] == "goal" for obj in resolved.scene.model_dump()["objects"])


def test_compile_task_builds_custom_locked_door_scene() -> None:
    task = TaskSpec(
        prompt="generate an environment with a maze and locked doors with keys",
        mission="generate an environment with a maze and locked doors with keys",
        template="custom",
        use_custom_layout=True,
        colors=["red"],
    )

    resolved = compile_task(task)

    assert resolved.env_id == "MiniGrid-Custom-v0"
    assert resolved.task.goal is not None
    assert resolved.task.goal.kind == "sequence"
    assert resolved.scene is not None
    objects = resolved.scene.model_dump()["objects"]
    assert any(obj["type"] == "key" and obj["color"] == "red" for obj in objects)
    assert any(
        obj["type"] == "door" and obj["color"] == "red" and obj["is_locked"] for obj in objects
    )
    assert any(obj["type"] == "goal" for obj in objects)


def test_compile_task_builds_composed_door_key_lava_crossing_scene() -> None:
    task = TaskSpec(
        prompt="generate a 9x9 env with a door key task and lava crossing",
        mission="generate a 9x9 env with a door key task and lava crossing",
        template="custom",
        width=9,
        height=9,
        features=["door_key", "lava_crossing"],
        use_custom_layout=True,
    )

    resolved = compile_task(task)

    assert resolved.env_id == "MiniGrid-Custom-v0"
    assert resolved.scene is not None
    assert resolved.scene.width == 9
    assert resolved.scene.height == 9
    assert resolved.task.features == ["door_key", "lava_crossing"]
    assert resolved.task.goal is not None
    assert resolved.task.goal.kind == "sequence"
    assert resolved.task.goal.steps[1].kind == "unlock"
    assert resolved.task.goal.steps[2].object_type == "lava"
    objects = resolved.scene.model_dump()["objects"]
    assert any(obj["type"] == "key" for obj in objects)
    assert any(obj["type"] == "door" and obj["is_locked"] for obj in objects)
    assert any(obj["type"] == "lava" for obj in objects)
    assert any(obj["type"] == "goal" for obj in objects)


def test_compile_task_rejects_unsupported_composed_scene() -> None:
    task = TaskSpec(
        prompt="generate an environment with a maze and locked doors with keys",
        mission="generate an environment with a maze and locked doors with keys",
        template="custom",
        features=["door_key", "maze"],
        use_custom_layout=True,
    )

    with pytest.raises(ValueError, match="unsupported composed custom environment"):
        compile_task(task)


def test_compile_task_repairs_empty_template_from_fetch_feature() -> None:
    task = TaskSpec(
        prompt="Create a room with several objects. Pick up the target object.",
        mission="Pick up the target object.",
        template="empty",
        size=8,
        width=8,
        height=8,
        num_rooms=1,
        num_objects=5,
        num_distractors=4,
        features=["fetch"],
    )

    resolved = compile_task(task)

    assert resolved.template == "fetch"
    assert resolved.env_id is not None
    assert "Fetch" in resolved.env_id


def test_compile_task_respects_explicit_dimensions_for_door_key_prompt() -> None:
    task = TaskSpec(
        prompt="Create a 9x9 room with a door and key.",
        mission="Create a 9x9 room with a door and key.",
        template="door_key",
        size=8,
    )

    resolved = compile_task(task)

    assert resolved.env_id == "MiniGrid-Custom-v0"
    assert resolved.template == "custom"
    assert resolved.task.width == 9
    assert resolved.task.height == 9
    assert resolved.scene is not None
    assert resolved.scene.width == 9
    assert resolved.scene.height == 9
    objects = resolved.scene.model_dump()["objects"]
    assert any(obj["type"] == "key" for obj in objects)
    assert any(obj["type"] == "door" and obj["is_locked"] for obj in objects)
    assert any(obj["type"] == "goal" for obj in objects)

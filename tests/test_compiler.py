from __future__ import annotations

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

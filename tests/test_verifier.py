from __future__ import annotations

from infenv.agent import solve_scene
from infenv.generator import generate_scene
from infenv.parser import parse_prompt
from infenv.verifier import verify
from infenv.world import Action, World


def test_pickup_goal_succeeds_only_after_pickup() -> None:
    scene = generate_scene(
        parse_prompt("make a warehouse with a box. Goal: pick up the box.", seed=2)
    )
    world = World(scene)
    box = next(obj for obj in scene.objects if obj.type == "box")
    door = scene.doors[0]

    before = verify(world, scene.goal)
    while world.agent_position[0] < door.position[0] - 1:
        world.step(Action.RIGHT)
    world.step(Action.TOGGLE)
    world.step(Action.RIGHT)
    target_x = box.position[0] - 1
    while world.agent_position[0] < target_x:
        world.step(Action.RIGHT)
    world.step(Action.PICKUP)
    after = verify(world, scene.goal)

    assert before.success is False
    assert after.success is True
    assert f"picked_up:{box.id}" in after.events


def test_unlock_goal_succeeds_only_after_unlock() -> None:
    scene = generate_scene(
        parse_prompt(
            "make a two-room warehouse with a red locked door, a red key in the first room. Goal: unlock the red door.",
            seed=3,
        )
    )
    world = World(scene)
    result = solve_scene(scene)

    assert result.success is True
    assert any(event.startswith("unlocked:door_red_1") for event in result.events)


def test_reach_goal_succeeds_only_on_goal_tile() -> None:
    scene = generate_scene(
        parse_prompt(
            "generate a maze with a blue key, a locked blue door, and a goal tile behind the door.",
            seed=2,
        )
    )
    world = World(scene)

    before = verify(world, scene.goal)
    result = solve_scene(scene)

    assert before.success is False
    assert result.success is True
    assert "goal_success" in result.events

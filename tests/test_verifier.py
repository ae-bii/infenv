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
    result = solve_scene(scene)

    assert scene.goal is not None
    before = verify(world, scene.goal)
    for action_name in result.actions:
        world.step(Action(action_name))
    after = verify(world, scene.goal)

    assert before.success is False
    assert result.success is True
    assert after.success is True
    assert f"picked_up:{box.id}" in after.events


def test_unlock_goal_succeeds_only_after_unlock() -> None:
    scene = generate_scene(
        parse_prompt(
            "make a two-room warehouse with a red locked door, a red key in the first room. Goal: unlock the red door.",
            seed=3,
        )
    )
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

    assert scene.goal is not None
    before = verify(world, scene.goal)
    result = solve_scene(scene)

    assert before.success is False
    assert result.success is True
    assert "goal_success" in result.events

from __future__ import annotations

from infenv.cli import main
from infenv.generator import generate_scene
from infenv.parser import parse_prompt
from infenv.schema import AgentSpec
from infenv.schema import EntityType
from infenv.schema import GoalSpec
from infenv.schema import GoalType
from infenv.schema import ObjectSpec
from infenv.schema import RoomSpec
from infenv.schema import SceneSpec
from infenv.world import Action, World


def _move_to(world: World, target_x: int, target_y: int) -> None:
    while world.agent_position[0] < target_x:
        world.step(Action.RIGHT)
    while world.agent_position[0] > target_x:
        world.step(Action.LEFT)
    while world.agent_position[1] < target_y:
        world.step(Action.DOWN)
    while world.agent_position[1] > target_y:
        world.step(Action.UP)


def test_world_unlocks_door_with_matching_key() -> None:
    scene = generate_scene(
        parse_prompt(
            "make a two-room warehouse with a red locked door, a red key in the first room, "
            "and a can on a table in the second room. Goal: pick up the can.",
            seed=7,
        )
    )
    world = World(scene)
    key = next(obj for obj in scene.objects if obj.type == "key")
    door = scene.doors[0]

    _move_to(world, key.position[0], key.position[1])
    world.step(Action.PICKUP)
    _move_to(world, door.position[0] - 1, door.position[1])
    world.step(Action.TOGGLE)

    assert door.id in world.doors
    assert world.doors[door.id].locked is False
    assert world.doors[door.id].open is True
    assert any(event.startswith("unlocked:") for event in world.event_log)


def test_world_picks_up_can_from_table_after_unlocking_door() -> None:
    scene = generate_scene(
        parse_prompt(
            "make a two-room warehouse with a red locked door, a red key in the first room, "
            "and a can on a table in the second room. Goal: pick up the can.",
            seed=8,
        )
    )
    world = World(scene)
    key = next(obj for obj in scene.objects if obj.type == "key")
    door = scene.doors[0]
    can = next(obj for obj in scene.objects if obj.type == "can")

    _move_to(world, key.position[0], key.position[1])
    world.step(Action.PICKUP)
    _move_to(world, door.position[0] - 1, door.position[1])
    world.step(Action.TOGGLE)
    world.step(Action.RIGHT)
    _move_to(world, can.position[0] - 1, can.position[1])
    world.step(Action.PICKUP)

    assert can.id in world.inventory
    assert world.success is True
    assert world.done is True
    assert any(event.startswith("entered_room:room_2") for event in world.event_log)
    assert world.event_log.count("goal_success") == 1


def test_world_records_reached_target_when_goto_object_succeeds() -> None:
    scene = SceneSpec(
        name="goto_object_scene",
        seed=0,
        width=8,
        height=8,
        theme="warehouse",
        rooms=[RoomSpec(id="room_1", rect=(1, 1, 6, 6))],
        doors=[],
        objects=[
            ObjectSpec(
                id="box_1",
                type=EntityType.BOX,
                position=(4, 3),
                pickup=True,
            )
        ],
        agent=AgentSpec(position=(2, 3), inventory=[]),
        goal=GoalSpec(type=GoalType.GOTO_OBJECT, target="box_1"),
    )
    world = World(scene)

    world.step(Action.RIGHT)

    assert world.success is True
    assert "reached:box_1" in world.event_log
    assert world.event_log.count("goal_success") == 1


def test_world_records_placed_target_when_place_object_succeeds() -> None:
    scene = SceneSpec(
        name="place_object_scene",
        seed=0,
        width=8,
        height=8,
        theme="warehouse",
        rooms=[RoomSpec(id="room_1", rect=(1, 1, 6, 6))],
        doors=[],
        objects=[
            ObjectSpec(
                id="can_1",
                type=EntityType.CAN,
                position=(2, 3),
                pickup=True,
            ),
            ObjectSpec(
                id="goal_1",
                type=EntityType.GOAL,
                position=(4, 3),
            ),
        ],
        agent=AgentSpec(position=(2, 2), inventory=[]),
        goal=GoalSpec(type=GoalType.PLACE_OBJECT, target="goal_1", required_item="can_1"),
    )
    world = World(scene)

    world.step(Action.DOWN)
    world.step(Action.PICKUP)
    _move_to(world, 4, 3)
    world.step(Action.DROP)

    assert world.success is True
    assert "placed:can_1:goal_1" in world.event_log
    assert world.event_log.count("goal_success") == 1


def test_world_observe_and_render_ascii_include_runtime_state() -> None:
    scene = generate_scene(
        parse_prompt("make a warehouse with a box. Goal: pick up the box.", seed=2)
    )
    world = World(scene)

    observation = world.observe()
    ascii_map = world.render_ascii()

    assert "agent_position" in observation.symbolic
    assert isinstance(observation.grid, list)
    assert "A" in ascii_map


def test_simulate_cli_prints_stepwise_output(capsys) -> None:
    exit_code = main(
        [
            "simulate",
            "--prompt",
            "make a warehouse with a box. Goal: pick up the box.",
            "--seed",
            "1",
            "--actions",
            "right,wait",
        ]
    )

    output = capsys.readouterr().out

    assert exit_code == 0
    assert "INITIAL" in output
    assert "STEP 1: right" in output

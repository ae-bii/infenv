from __future__ import annotations

from infenv.env import InfEnv
from infenv.schema import AgentSpec
from infenv.schema import GoalSpec
from infenv.schema import GoalType
from infenv.schema import ObjectSpec
from infenv.schema import RoomSpec
from infenv.schema import SceneSpec
from infenv.validator import validate_scene
from infenv.world import Action
from infenv.world import World


def test_validate_scene_accepts_box_container_overlap() -> None:
    scene = _box_container_scene()

    report = validate_scene(scene)

    assert report.valid is True


def test_world_reveals_box_contents_and_allows_pickup() -> None:
    scene = _box_container_scene()
    world = World(scene)

    world.step(Action.TOGGLE)

    assert world.objects["box_1"].state["open"] is True
    assert world.objects["key_1"].hidden is False

    world.step(Action.PICKUP)

    assert "key_1" in world.inventory
    assert world.success is True
    assert world.done is True


def test_env_terminates_when_agent_steps_on_lava() -> None:
    scene = _lava_scene()
    env = InfEnv(scene)

    _, _, terminated, truncated, info = env.step(Action.RIGHT)

    assert terminated is True
    assert truncated is False
    assert info["failed"] is True
    assert info["failure_reason"] == "stepped_on_lava"
    assert env.world.failed is True


def test_env_terminates_when_moving_obstacle_hits_agent() -> None:
    scene = _moving_obstacle_scene()
    env = InfEnv(scene)

    _, _, terminated, truncated, info = env.step(Action.WAIT)

    assert terminated is True
    assert truncated is False
    assert info["failed"] is True
    assert info["failure_reason"] == "moving_obstacle_hit_agent"
    assert env.world.failed is True


def _box_container_scene() -> SceneSpec:
    return SceneSpec(
        name="box_container_scene",
        seed=0,
        width=6,
        height=6,
        theme="warehouse",
        rooms=[RoomSpec(id="room_1", rect=(1, 1, 4, 4))],
        doors=[],
        objects=[
            ObjectSpec(
                id="box_1",
                type="box",
                position=(3, 2),
                pickup=True,
                contains="key_1",
            ),
            ObjectSpec(
                id="key_1",
                type="key",
                position=(3, 2),
                color="blue",
                pickup=True,
                state={"hidden": True},
            ),
        ],
        agent=AgentSpec(position=(2, 2), inventory=[]),
        goal=GoalSpec(type=GoalType.PICKUP, target="key_1"),
    )


def _lava_scene() -> SceneSpec:
    return SceneSpec(
        name="lava_scene",
        seed=0,
        width=6,
        height=6,
        theme="warehouse",
        rooms=[RoomSpec(id="room_1", rect=(1, 1, 4, 4))],
        doors=[],
        objects=[
            ObjectSpec(id="lava_1", type="lava", position=(3, 2)),
            ObjectSpec(id="goal_1", type="goal", position=(4, 2)),
        ],
        agent=AgentSpec(position=(2, 2), inventory=[]),
        goal=GoalSpec(type=GoalType.REACH_GOAL, target="goal_1"),
    )


def _moving_obstacle_scene() -> SceneSpec:
    return SceneSpec(
        name="moving_obstacle_scene",
        seed=0,
        width=6,
        height=6,
        theme="warehouse",
        rooms=[RoomSpec(id="room_1", rect=(1, 1, 4, 4))],
        doors=[],
        objects=[
            ObjectSpec(
                id="moving_1",
                type="moving_obstacle",
                position=(1, 2),
                state={"velocity": [1, 0], "direction": "horizontal"},
            ),
            ObjectSpec(id="goal_1", type="goal", position=(4, 4)),
        ],
        agent=AgentSpec(position=(2, 2), inventory=[]),
        goal=GoalSpec(type=GoalType.GOTO_POSITION, position=(4, 4)),
    )

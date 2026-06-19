from __future__ import annotations

from infenv.env import InfEnv
from infenv.generator import generate_scene
from infenv.parser import parse_prompt
from infenv.schema import AgentSpec
from infenv.schema import EntityType
from infenv.schema import GoalSpec
from infenv.schema import GoalType
from infenv.schema import ObjectSpec
from infenv.schema import RoomSpec
from infenv.schema import SceneSpec
from infenv.world import Action


def _goto_object_scene() -> SceneSpec:
    return SceneSpec(
        name="goto_object_reward_scene",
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


def test_dense_reward_includes_step_penalty() -> None:
    scene = generate_scene(
        parse_prompt(
            "make a two-room warehouse with a red key, red locked door, and can on table. Goal: pick up the can.",
            seed=2,
        )
    )
    env = InfEnv(scene, reward_mode="dense", max_steps=5)
    env.reset(seed=2)

    _, reward, _, _, _ = env.step(Action.WAIT)

    assert isinstance(reward, float)
    assert reward < 0.0


def test_event_reward_returns_process_signals() -> None:
    env = InfEnv(_goto_object_scene(), reward_mode="event", max_steps=5)
    env.reset(seed=0)

    _, reward, _, _, _ = env.step(Action.RIGHT)

    assert isinstance(reward, dict)
    assert set(reward) == {
        "picked_up_key",
        "unlocked_door",
        "opened_door",
        "entered_goal_room",
        "reached_target",
        "placed_target",
        "picked_up_target",
        "goal_success",
    }
    assert all(isinstance(value, int) for value in reward.values())
    assert reward["reached_target"] == 1
    assert reward["goal_success"] == 1

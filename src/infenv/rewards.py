"""Reward modes for InfEnv episodes."""

from __future__ import annotations

from collections.abc import Sequence

from infenv.schema import GoalExpr
from infenv.schema import EntityType
from infenv.schema import GoalSpec
from infenv.schema import GoalType
from infenv.world import World

RewardValue = float | dict[str, int]


def compute_reward(
    mode: str,
    *,
    world: World,
    goal: GoalSpec | GoalExpr | None,
    events: Sequence[str],
) -> RewardValue:
    """Compute the per-step reward for the configured mode."""
    if mode == "sparse":
        return 1.0 if world.success else 0.0
    if not isinstance(goal, GoalSpec):
        if mode == "dense":
            return -0.001 + (1.0 if world.success else 0.0)
        if mode == "event":
            return {"goal_success": int(world.success)}
        msg = f"unsupported reward mode: {mode}"
        raise ValueError(msg)
    if mode == "dense":
        return _dense_reward(world, goal, events)
    if mode == "event":
        return _event_reward(world, goal, events)

    msg = f"unsupported reward mode: {mode}"
    raise ValueError(msg)


def _dense_reward(world: World, goal: GoalSpec, events: Sequence[str]) -> float:
    reward = -0.001

    if any(event.startswith("picked_up:") and _picked_up_key(world, event) for event in events):
        reward += 0.2
    if any(event.startswith("unlocked:") for event in events):
        reward += 0.3
    if any(event.startswith("opened:") for event in events):
        reward += 0.1
    if _entered_goal_room(world, goal, events):
        reward += 0.2
    if _reached_target(world, goal, events):
        reward += 0.3
    if _placed_target(world, goal, events):
        reward += 0.4
    if world.success:
        reward += 1.0

    return reward


def _event_reward(world: World, goal: GoalSpec, events: Sequence[str]) -> dict[str, int]:
    return {
        "picked_up_key": int(
            any(event.startswith("picked_up:") and _picked_up_key(world, event) for event in events)
        ),
        "unlocked_door": int(any(event.startswith("unlocked:") for event in events)),
        "opened_door": int(any(event.startswith("opened:") for event in events)),
        "entered_goal_room": int(_entered_goal_room(world, goal, events)),
        "reached_target": int(_reached_target(world, goal, events)),
        "placed_target": int(_placed_target(world, goal, events)),
        "picked_up_target": int(_picked_up_target(world, goal, events)),
        "goal_success": int(world.success),
    }


def _picked_up_key(world: World, event: str) -> bool:
    object_id = event.partition(":")[2]
    obj = world.objects.get(object_id)
    return obj is not None and obj.type == EntityType.KEY


def _picked_up_target(world: World, goal: GoalSpec, events: Sequence[str]) -> bool:
    if goal.target is None:
        return False
    if goal.type == GoalType.PICKUP and goal.target in world.inventory:
        return True
    return any(event == f"picked_up:{goal.target}" for event in events)


def _entered_goal_room(world: World, goal: GoalSpec, events: Sequence[str]) -> bool:
    room_id = _goal_room_id(world, goal)
    if room_id is None:
        return False
    return f"entered_room:{room_id}" in events


def _reached_target(world: World, goal: GoalSpec, events: Sequence[str]) -> bool:
    if goal.type != GoalType.GOTO_OBJECT or goal.target is None:
        return False
    return f"reached:{goal.target}" in events


def _placed_target(world: World, goal: GoalSpec, events: Sequence[str]) -> bool:
    if goal.type != GoalType.PLACE_OBJECT:
        return False
    if goal.required_item is None or goal.target is None:
        return False
    return f"placed:{goal.required_item}:{goal.target}" in events


def _goal_room_id(world: World, goal: GoalSpec) -> str | None:
    position: tuple[int, int] | None = goal.position

    if position is None and goal.target is not None:
        target_object = world.objects.get(goal.target)
        if target_object is not None:
            position = target_object.position

    if position is None:
        return None

    for room in world.spec.rooms:
        x, y, width, height = room.rect
        if x < position[0] < x + width - 1 and y < position[1] < y + height - 1:
            return room.id

    return None

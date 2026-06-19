"""Objective verification and event hooks."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from infenv.schema import GoalSpec, GoalType
from infenv.world import World


class VerificationResult(BaseModel):
    """Result of verifying a world against a goal."""

    model_config = ConfigDict(extra="forbid")

    success: bool
    goal: dict[str, object]
    events: list[str] = Field(default_factory=list)
    failure_reason: str | None = None


def verify(world: World, goal: GoalSpec) -> VerificationResult:
    """Verify that the current world state satisfies the requested goal."""
    success = _goal_satisfied(world, goal)
    events = _augment_events(world, goal, success)
    failure_reason = None if success else _failure_reason(goal)

    return VerificationResult(
        success=success,
        goal=_goal_payload(goal),
        events=events,
        failure_reason=failure_reason,
    )


def _goal_satisfied(world: World, goal: GoalSpec) -> bool:
    if goal.type == GoalType.PICKUP:
        return goal.target in world.inventory or any(
            event == f"picked_up:{goal.target}" for event in world.event_log
        )

    if goal.type == GoalType.GOTO_OBJECT:
        target = world.objects.get(goal.target or "")
        return target is not None and world._is_adjacent_or_same(
            world.agent_position, target.position
        )

    if goal.type == GoalType.GOTO_POSITION:
        return goal.position == world.agent_position

    if goal.type == GoalType.UNLOCK_DOOR:
        door = world.doors.get(goal.target or "")
        return door is not None and not door.locked

    if goal.type == GoalType.REACH_GOAL:
        target = world.objects.get(goal.target or "")
        return target is not None and target.position == world.agent_position

    if goal.type == GoalType.PLACE_OBJECT:
        item = world.objects.get(goal.required_item or "")
        target = world.objects.get(goal.target or "")
        return (
            item is not None
            and target is not None
            and (item.position == target.position or item.on == target.id)
        )

    return False


def _augment_events(world: World, goal: GoalSpec, success: bool) -> list[str]:
    events = list(world.event_log)
    object_by_id = world.objects
    room_by_id = {room.id: room for room in world.spec.rooms}

    entered_rooms = []
    for room_id, room in room_by_id.items():
        x, y, width, height = room.rect
        if (
            x < world.agent_position[0] < x + width - 1
            and y < world.agent_position[1] < y + height - 1
        ):
            entered_rooms.append(f"entered_room:{room_id}")
    for event in entered_rooms:
        if event not in events:
            events.append(event)

    if goal.type == GoalType.GOTO_OBJECT and goal.target is not None and success:
        reached_event = f"reached:{goal.target}"
        if reached_event not in events:
            events.append(reached_event)

    if (
        goal.type == GoalType.PLACE_OBJECT
        and goal.required_item is not None
        and goal.target is not None
        and success
    ):
        placed_event = f"placed:{goal.required_item}:{goal.target}"
        if placed_event not in events:
            events.append(placed_event)

    if success and "goal_success" not in events:
        events.append("goal_success")

    return events


def _goal_payload(goal: GoalSpec) -> dict[str, object]:
    payload: dict[str, object] = {"type": str(goal.type)}
    if goal.target is not None:
        payload["target"] = goal.target
    if goal.position is not None:
        payload["position"] = goal.position
    if goal.required_item is not None:
        payload["required_item"] = goal.required_item
    return payload


def _failure_reason(goal: GoalSpec) -> str:
    return f"Goal not satisfied: {goal.type}"

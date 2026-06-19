"""Objective verification and event hooks."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from infenv.schema import GoalExpr, GoalSpec, GoalType
from infenv.schema import goal_is_satisfied
from infenv.schema import goal_payload
from infenv.world import World


class VerificationResult(BaseModel):
    """Result of verifying a world against a goal."""

    model_config = ConfigDict(extra="forbid")

    success: bool
    goal: dict[str, object]
    events: list[str] = Field(default_factory=list)
    failure_reason: str | None = None


def verify(world: World, goal: GoalSpec | GoalExpr | None) -> VerificationResult:
    """Verify that the current world state satisfies the requested goal."""
    success = goal_is_satisfied(world, goal)
    events = _augment_events(world, goal, success)
    failure_reason = None if success else _failure_reason(goal)

    return VerificationResult(
        success=success,
        goal=_goal_payload(goal),
        events=events,
        failure_reason=failure_reason,
    )


def _augment_events(world: World, goal: GoalSpec | GoalExpr | None, success: bool) -> list[str]:
    events = list(world.event_log)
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

    if isinstance(goal, GoalSpec):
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


def _goal_payload(goal: GoalSpec | GoalExpr | None) -> dict[str, object]:
    return goal_payload(goal)


def _failure_reason(goal: GoalSpec | GoalExpr | None) -> str:
    if goal is None:
        return "Goal not satisfied"
    if isinstance(goal, GoalSpec):
        return f"Goal not satisfied: {goal.type}"
    if goal.kind == "predicate" and goal.predicate is not None:
        return f"Goal not satisfied: {goal.predicate}"
    return f"Goal not satisfied: {goal.kind}"

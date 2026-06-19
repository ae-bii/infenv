"""Goal registry for InfEnv."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class GoalDef:
    """Definition of a supported goal type."""

    type: str
    needs_target: bool = True
    needs_position: bool = False
    needs_required_item: bool = False


GOAL_DEFS: dict[str, GoalDef] = {
    "goto_object": GoalDef("goto_object"),
    "goto_position": GoalDef("goto_position", needs_target=False, needs_position=True),
    "pickup": GoalDef("pickup"),
    "unlock_door": GoalDef("unlock_door"),
    "place_object": GoalDef("place_object", needs_required_item=True),
    "reach_goal": GoalDef("reach_goal"),
}


def get_goal_def(goal_type: str) -> GoalDef | None:
    """Return the registered goal definition, if present."""
    return GOAL_DEFS.get(goal_type)

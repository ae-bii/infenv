"""MiniGrid action helpers."""

from __future__ import annotations

MINIGRID_ACTIONS = {
    "left": 0,
    "right": 1,
    "forward": 2,
    "pickup": 3,
    "drop": 4,
    "toggle": 5,
    "done": 6,
}

VALID_ACTION_NAMES = tuple(MINIGRID_ACTIONS)


def normalize_action(action: int | str) -> int:
    """Normalize a MiniGrid action into its integer index."""

    if isinstance(action, int):
        if 0 <= action <= 6:
            return action
        raise ValueError(f"invalid MiniGrid action index: {action}")

    name = action.strip().lower()
    if name not in MINIGRID_ACTIONS:
        raise ValueError(
            f"invalid action {action!r}. Valid actions: {', '.join(VALID_ACTION_NAMES)}"
        )
    return MINIGRID_ACTIONS[name]


def action_name(action: int | str) -> str:
    """Return the canonical action name."""

    if isinstance(action, str):
        return action.strip().lower()
    for name, index in MINIGRID_ACTIONS.items():
        if index == action:
            return name
    return str(action)

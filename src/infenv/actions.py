"""Action types and controller adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from infenv.world import Action


GridActionName = Literal[
    "UP",
    "DOWN",
    "LEFT",
    "RIGHT",
    "PICKUP",
    "DROP",
    "TOGGLE",
    "WAIT",
]


@dataclass(frozen=True)
class GridAction:
    """Canonical policy-facing grid action."""

    name: GridActionName


@dataclass(frozen=True)
class Controller2DAction:
    """Controller-style 2D action surface."""

    move_x: float = 0.0
    move_y: float = 0.0
    pickup: bool = False
    interact: bool = False
    drop: bool = False


@dataclass(frozen=True)
class Controller3DAction:
    """Controller-style 3D action surface."""

    move_forward: float = 0.0
    move_backward: float = 0.0
    move_left: float = 0.0
    move_right: float = 0.0
    mouse_dx: float = 0.0
    mouse_dy: float = 0.0
    pickup: bool = False
    interact: bool = False
    drop: bool = False


VALID_GRID_ACTIONS: tuple[GridActionName, ...] = (
    "UP",
    "DOWN",
    "LEFT",
    "RIGHT",
    "PICKUP",
    "DROP",
    "TOGGLE",
    "WAIT",
)


def normalize_action(action) -> GridAction:
    """Normalize supported action inputs to a canonical grid action."""
    if isinstance(action, GridAction):
        return action
    if isinstance(action, Controller2DAction):
        return controller_2d_to_grid(action)
    if isinstance(action, Controller3DAction):
        return controller_3d_to_grid_stub(action)
    if isinstance(action, Action):
        return GridAction(action.name)
    if isinstance(action, str):
        return GridAction(_coerce_grid_name(action))
    msg = f"unsupported action type: {type(action)!r}"
    raise TypeError(msg)


def controller_2d_to_grid(action: Controller2DAction) -> GridAction:
    """Convert a controller-style 2D action to the grid action space."""
    if action.pickup:
        return GridAction("PICKUP")
    if action.interact:
        return GridAction("TOGGLE")
    if action.drop:
        return GridAction("DROP")

    if abs(action.move_x) >= abs(action.move_y):
        if action.move_x > 0:
            return GridAction("RIGHT")
        if action.move_x < 0:
            return GridAction("LEFT")
    if action.move_y > 0:
        return GridAction("DOWN")
    if action.move_y < 0:
        return GridAction("UP")
    return GridAction("WAIT")


def controller_3d_to_grid_stub(action: Controller3DAction) -> GridAction:
    """Best-effort controller-3D to grid mapping stub."""
    if action.pickup:
        return GridAction("PICKUP")
    if action.interact:
        return GridAction("TOGGLE")
    if action.drop:
        return GridAction("DROP")

    horizontal = action.move_right - action.move_left
    vertical = action.move_backward - action.move_forward
    return controller_2d_to_grid(Controller2DAction(move_x=horizontal, move_y=vertical))


def to_world_action(action) -> Action:
    """Convert a supported policy action into the runtime `Action` enum."""
    grid_action = normalize_action(action)
    return Action(grid_action.name.lower())


def _coerce_grid_name(text: str) -> GridActionName:
    candidate = text.strip().upper()
    for valid_action in VALID_GRID_ACTIONS:
        if candidate == valid_action:
            return valid_action
    msg = f"unsupported grid action: {text}"
    raise ValueError(msg)

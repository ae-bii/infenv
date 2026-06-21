"""Controller-style action models for pixel-backed policies."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class ControllerAction(BaseModel):
    """A controller-style action compatible with mounted vision policies."""

    model_config = ConfigDict(extra="forbid")

    move_forward: float = 0.0
    move_backward: float = 0.0
    move_left: float = 0.0
    move_right: float = 0.0
    mouse_delta_x: float = 0.0
    mouse_delta_y: float = 0.0
    interact: bool = False
    pickup: bool = False
    drop: bool = False
    done: bool = False


class ControllerActionTrace(BaseModel):
    """A trace row recording controller intent and translated MiniGrid action."""

    model_config = ConfigDict(extra="forbid")

    controller_action: ControllerAction
    translated_action: str
    reason: str

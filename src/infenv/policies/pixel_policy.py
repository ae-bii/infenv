"""Pixel-backed policy interfaces and a lightweight stub implementation."""

from __future__ import annotations

from typing import Any
from typing import Protocol

import numpy as np

from infenv.controller import ControllerAction
from infenv.controller_adapter import MiniGridControllerAdapter


class PixelPolicy(Protocol):
    """Policy interface for frame-based controllers."""

    requires_pixels: bool

    def reset(self, task: dict[str, Any]) -> None: ...

    def act_pixels(self, frame: np.ndarray, info: dict[str, Any]) -> ControllerAction: ...


class PixelStubPolicy:
    """A deterministic frame-based stub used for tests and smoke runs."""

    requires_pixels = True

    def __init__(self):
        self.step = 0
        self.last_reason: str | None = None
        self.last_controller_action: ControllerAction | None = None
        self.last_translated_action: str | None = None
        self.adapter = MiniGridControllerAdapter()

    def reset(self, task: dict[str, Any]) -> None:
        del task
        self.step = 0
        self.last_reason = "pixel stub reset"
        self.last_controller_action = None
        self.last_translated_action = None

    def act_pixels(self, frame: np.ndarray, info: dict[str, Any]) -> ControllerAction:
        del frame, info
        pattern = self.step % 4
        if pattern == 0:
            return ControllerAction(move_forward=1.0)
        if pattern == 1:
            return ControllerAction(mouse_delta_x=1.0)
        if pattern == 2:
            return ControllerAction(pickup=True)
        return ControllerAction(done=True)

    def act(self, obs: Any, info: dict[str, Any] | None = None) -> str:
        del obs
        info = info or {}
        frame = info.get("rendered_frame")
        if frame is None:
            frame = info.get("frame")
        if frame is None:
            frame = np.zeros((1, 1, 3), dtype=np.uint8)
        controller_action = self.act_pixels(np.asarray(frame), info)
        primitive = self.adapter.translate(controller_action)
        self.last_controller_action = controller_action
        self.last_translated_action = primitive
        self.last_reason = (
            "pixel stub controller="
            f"{controller_action.model_dump(mode='json')} -> {primitive}; {self.adapter.last_reason}"
        )
        self.step += 1
        return primitive

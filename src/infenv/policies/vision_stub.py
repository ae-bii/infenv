"""Heuristic vision stub navigator."""

from __future__ import annotations

from typing import Any


class VisionStubPolicy:
    """A tiny heuristic policy used for smoke tests."""

    def __init__(self):
        self.step = 0
        self.last_reason: str | None = None

    def reset(self, task: dict[str, Any]) -> None:
        del task
        self.step = 0
        self.last_reason = "vision stub reset"

    def act(self, obs: Any, info: dict[str, Any] | None = None) -> str:
        del obs, info
        self.step += 1
        if self.step % 5 == 0:
            self.last_reason = "vision stub turns right periodically"
            return "right"
        self.last_reason = "vision stub moves forward"
        return "forward"

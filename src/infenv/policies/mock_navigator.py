"""Deterministic offline navigator."""

from __future__ import annotations

from typing import Any


class MockNavigatorPolicy:
    """A small deterministic navigator used for offline runs."""

    def __init__(self):
        self._actions = ["forward", "right", "forward", "pickup", "toggle", "done"]
        self._index = 0
        self.last_reason: str | None = None

    def reset(self, task: dict[str, Any]) -> None:
        del task
        self._index = 0
        self.last_reason = "mock reset"

    def act(self, obs: Any, info: dict[str, Any] | None = None) -> str:
        del obs, info
        if self._index >= len(self._actions):
            self.last_reason = "mock exhausted; done"
            return "done"
        action = self._actions[self._index]
        self._index += 1
        self.last_reason = f"mock selected {action}"
        return action

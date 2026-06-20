"""Keyboard policy for interactive smoke testing."""

from __future__ import annotations

from typing import Any


KEYBOARD_MAP = {
    "a": "left",
    "d": "right",
    "w": "forward",
    " ": "pickup",
    "q": "drop",
    "e": "toggle",
    "": "done",
}


class KeyboardPolicy:
    """Prompt the user for each next action."""

    def __init__(self):
        self.last_reason = "keyboard policy"

    def reset(self, task: dict[str, Any]) -> None:
        del task
        self.last_reason = "keyboard reset"

    def act(self, obs: Any, info: dict[str, Any] | None = None) -> str:
        del obs, info
        key = input("action [a/d/w/space/q/e/enter]: ")
        action = KEYBOARD_MAP.get(key, "done")
        self.last_reason = f"keyboard selected {action}"
        return action

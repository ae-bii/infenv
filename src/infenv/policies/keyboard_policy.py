"""Interactive keyboard-driven policy."""

from __future__ import annotations

from infenv.actions import normalize_action
from infenv.policies.base import Policy


class KeyboardPolicy(Policy):
    """Policy that reads actions from stdin."""

    def __init__(self):
        self.task: dict[str, object] = {}

    def reset(self, task: dict) -> None:
        self.task = dict(task)

    def act(self, obs):
        del obs
        return normalize_action(input("action> "))

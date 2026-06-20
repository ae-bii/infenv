"""Random policy for MiniGrid."""

from __future__ import annotations

from typing import Any


class RandomPolicy:
    """Sample actions directly from the environment action space."""

    def __init__(self, action_space):
        self.action_space = action_space
        self.last_reason = "random policy"

    def reset(self, task: dict[str, Any]) -> None:
        del task
        self.last_reason = "random policy reset"

    def act(self, obs: Any, info: dict[str, Any] | None = None) -> int:
        del obs, info
        self.last_reason = "sampled from action space"
        return int(self.action_space.sample())

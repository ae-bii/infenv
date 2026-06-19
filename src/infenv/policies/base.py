"""Policy interface for attaching agents to an InfEnv runtime."""

from __future__ import annotations

from abc import ABC, abstractmethod


class Policy(ABC):
    """Abstract policy interface."""

    @abstractmethod
    def reset(self, task: dict) -> None:
        """Reset the policy for a new task description."""

    @abstractmethod
    def act(self, obs):
        """Return the next action for the given observation."""

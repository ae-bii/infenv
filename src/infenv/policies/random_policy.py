"""Random smoke-test policy."""

from __future__ import annotations

from random import Random

from infenv.actions import GridAction
from infenv.actions import GridActionName
from infenv.policies.base import Policy

RANDOM_ACTIONS: tuple[GridActionName, ...] = (
    "UP",
    "DOWN",
    "LEFT",
    "RIGHT",
    "PICKUP",
    "TOGGLE",
    "WAIT",
)


class RandomPolicy(Policy):
    """Policy that samples uniformly from the supported grid actions."""

    def __init__(self, seed: int | None = None):
        self._rng = Random(seed)
        self.task: dict[str, object] = {}

    def reset(self, task: dict) -> None:
        self.task = dict(task)

    def act(self, obs):
        del obs
        return GridAction(self._rng.choice(RANDOM_ACTIONS))

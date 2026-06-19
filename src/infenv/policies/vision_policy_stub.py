"""Vision-policy attachment stub."""

from __future__ import annotations

from infenv.actions import Controller2DAction
from infenv.actions import controller_2d_to_grid
from infenv.policies.base import Policy


class VisionPolicyStub(Policy):
    """Placeholder for an RGB-based mounted policy."""

    def __init__(self):
        self.task: dict[str, object] = {}

    def reset(self, task: dict) -> None:
        self.task = dict(task)

    def act(self, obs):
        frame = obs["rgb"] if isinstance(obs, dict) else obs
        del frame

        controller_action = Controller2DAction(move_x=1.0)
        return controller_2d_to_grid(controller_action)

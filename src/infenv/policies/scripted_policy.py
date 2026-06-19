"""Oracle policy backed by the symbolic scene solver."""

from __future__ import annotations

from infenv.actions import GridAction
from infenv.actions import GridActionName
from infenv.agent import solve_scene
from infenv.policies.base import Policy
from infenv.schema import SceneSpec

ACTION_MAP: dict[str, GridActionName] = {
    "up": "UP",
    "down": "DOWN",
    "left": "LEFT",
    "right": "RIGHT",
    "pickup": "PICKUP",
    "drop": "DROP",
    "toggle": "TOGGLE",
    "wait": "WAIT",
}


class ScriptedPolicy(Policy):
    """Symbolic oracle that reuses the built-in scene solver."""

    def __init__(self, max_steps: int = 500):
        self.max_steps = max_steps
        self.task: dict[str, object] = {}
        self.plan: list[GridAction] = []
        self._index = 0

    def reset(self, task: dict) -> None:
        self.task = dict(task)
        self._index = 0
        self.plan = []

        scene = self._scene_spec_from_task(task)
        if scene is None:
            return

        result = solve_scene(scene, max_steps=self.max_steps)
        self.plan = [
            GridAction(ACTION_MAP[action]) for action in result.actions if action in ACTION_MAP
        ]

    def act(self, obs):
        del obs
        if self._index < len(self.plan):
            action = self.plan[self._index]
            self._index += 1
            return action
        return GridAction("WAIT")

    def _scene_spec_from_task(self, task: dict) -> SceneSpec | None:
        for key in ("scene", "scene_spec", "spec"):
            payload = task.get(key)
            if payload is None:
                continue
            if isinstance(payload, SceneSpec):
                return payload
            if isinstance(payload, dict):
                return SceneSpec.model_validate(payload)
        return None

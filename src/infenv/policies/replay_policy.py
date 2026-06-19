"""Policy that replays a recorded action trace."""

from __future__ import annotations

import json
from pathlib import Path

from infenv.actions import GridAction
from infenv.actions import normalize_action
from infenv.policies.base import Policy


class ReplayPolicy(Policy):
    """Replay a saved action sequence from a JSON trace."""

    def __init__(self, trace_path: str | Path):
        self.trace_path = Path(trace_path)
        self.task: dict[str, object] = {}
        self._actions = self._load_actions(self.trace_path)
        self._index = 0

    def reset(self, task: dict) -> None:
        self.task = dict(task)
        self._index = 0

    def act(self, obs):
        del obs
        if self._index < len(self._actions):
            action = self._actions[self._index]
            self._index += 1
            return action
        return GridAction("WAIT")

    def _load_actions(self, trace_path: Path) -> list[GridAction]:
        payload = json.loads(trace_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            raw_actions = payload.get("actions", payload.get("trace", []))
        else:
            raw_actions = payload

        actions: list[GridAction] = []
        for item in raw_actions:
            if isinstance(item, dict):
                candidate = item.get("action", item.get("name"))
            else:
                candidate = item
            if candidate is None:
                continue
            actions.append(normalize_action(candidate))
        return actions

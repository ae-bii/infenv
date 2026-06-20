"""Replay policy for saved traces."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class ReplayPolicy:
    """Replay a saved action sequence from a JSON trace."""

    def __init__(self, trace_path: str | Path):
        self.trace_path = Path(trace_path)
        self._actions = self._load_actions(self.trace_path)
        self._index = 0
        self.last_reason = "replay policy"

    def reset(self, task: dict[str, Any]) -> None:
        del task
        self._index = 0
        self.last_reason = "replay reset"

    def act(self, obs: Any, info: dict[str, Any] | None = None) -> str:
        del obs, info
        if self._index < len(self._actions):
            action = self._actions[self._index]
            self._index += 1
            self.last_reason = f"replayed {action}"
            return action
        self.last_reason = "replay exhausted; done"
        return "done"

    def _load_actions(self, trace_path: Path) -> list[str]:
        payload = json.loads(trace_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            raw_actions = payload.get("actions", payload.get("trace", []))
        else:
            raw_actions = payload

        actions: list[str] = []
        for item in raw_actions:
            if isinstance(item, dict):
                candidate = item.get("action", item.get("name"))
            else:
                candidate = item
            if candidate is None:
                continue
            actions.append(str(candidate).strip().lower())
        return actions

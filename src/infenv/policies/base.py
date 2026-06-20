"""Policy interface for the MiniGrid harness."""

from __future__ import annotations

from typing import Any, Protocol


class Policy(Protocol):
    """Shared protocol for all policies."""

    def reset(self, task: dict[str, Any]) -> None:
        ...

    def act(self, obs: Any, info: dict[str, Any] | None = None) -> int | str:
        ...

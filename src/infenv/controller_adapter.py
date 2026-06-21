"""Translate controller-style actions into MiniGrid primitives."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from typing import Deque

from infenv.controller import ControllerAction


class MiniGridControllerAdapter:
    """Translate controller signals into one primitive MiniGrid action."""

    def __init__(
        self,
        *,
        turn_threshold: float = 0.25,
        move_threshold: float = 0.25,
    ):
        self.turn_threshold = turn_threshold
        self.move_threshold = move_threshold
        self.queue: Deque[str] = deque()
        self.last_reason = "idle controller fallback"

    def translate(self, action: ControllerAction) -> str:
        if self.queue:
            primitive = self.queue.popleft()
            self.last_reason = f"queued primitive {primitive}"
            return primitive

        if action.done:
            self.last_reason = "controller requested done"
            return "done"
        if action.pickup:
            self.last_reason = "controller requested pickup"
            return "pickup"
        if action.drop:
            self.last_reason = "controller requested drop"
            return "drop"
        if action.interact:
            self.last_reason = "controller requested interact"
            return "toggle"

        if action.mouse_delta_x > self.turn_threshold:
            self.last_reason = "controller mouse_delta_x -> right"
            return "right"
        if action.mouse_delta_x < -self.turn_threshold:
            self.last_reason = "controller mouse_delta_x -> left"
            return "left"

        if action.move_forward > self.move_threshold:
            self.last_reason = "controller move_forward -> forward"
            return "forward"
        if action.move_backward > self.move_threshold:
            self.queue.extend(self._macro(["right", "right", "forward"]))
            self.last_reason = "controller move_backward -> right,right,forward"
            return self.queue.popleft()
        if action.move_left > self.move_threshold:
            self.queue.extend(self._macro(["left", "forward"]))
            self.last_reason = "controller move_left -> left,forward"
            return self.queue.popleft()
        if action.move_right > self.move_threshold:
            self.queue.extend(self._macro(["right", "forward"]))
            self.last_reason = "controller move_right -> right,forward"
            return self.queue.popleft()

        self.last_reason = "idle controller fallback"
        return "left"

    def _macro(self, actions: Iterable[str]) -> list[str]:
        return [action for action in actions if action]

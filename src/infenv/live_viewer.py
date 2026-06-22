"""Lazy pygame-backed live frame viewer."""

from __future__ import annotations

from typing import Any

import numpy as np

from infenv.pygame_compat import import_pygame


class PygameFrameViewer:
    """Display rgb_array frames in a pygame window when requested."""

    def __init__(
        self,
        *,
        window_title: str = "InfEnv Live View",
        scale: int = 3,
    ):
        self.window_title = window_title
        self.scale = max(1, int(scale))
        self._pygame = import_pygame()
        self._screen = None
        self._frame_size: tuple[int, int] | None = None
        self._closed = False

    def show(self, frame: Any, info: dict[str, Any] | None = None) -> None:
        if frame is None or self._closed:
            return
        frame_array = np.asarray(frame)
        if frame_array.ndim != 3:
            return
        self._ensure_window(frame_array, info or {})
        if self._screen is None:
            return
        surface = self._pygame.surfarray.make_surface(frame_array.swapaxes(0, 1))
        if self.scale != 1:
            surface = self._pygame.transform.scale(
                surface,
                (int(frame_array.shape[1] * self.scale), int(frame_array.shape[0] * self.scale)),
            )
        self._screen.blit(surface, (0, 0))
        self._pygame.display.flip()
        for event in self._pygame.event.get():
            if event.type == self._pygame.QUIT:
                self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        display = getattr(self._pygame, "display", None)
        quit_display = getattr(display, "quit", None)
        if callable(quit_display):
            try:
                quit_display()
            except Exception:
                pass
        quit_pygame = getattr(self._pygame, "quit", None)
        if callable(quit_pygame):
            try:
                quit_pygame()
            except Exception:
                pass
        self._screen = None
        self._frame_size = None

    def _ensure_window(self, frame: np.ndarray, info: dict[str, Any]) -> None:
        if self._screen is not None and self._frame_size == (frame.shape[1], frame.shape[0]):
            return
        self._pygame.init()
        width = int(frame.shape[1] * self.scale)
        height = int(frame.shape[0] * self.scale)
        self._screen = self._pygame.display.set_mode((width, height))
        title = self.window_title
        mission = info.get("mission")
        if mission:
            title = f"{title} - {mission}"
        self._pygame.display.set_caption(title)
        self._frame_size = (int(frame.shape[1]), int(frame.shape[0]))

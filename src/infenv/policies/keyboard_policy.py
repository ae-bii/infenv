"""Pygame-backed keyboard policy for interactive MiniGrid play."""

from __future__ import annotations

from threading import Event
from typing import Any

import numpy as np

from infenv.pygame_compat import import_pygame


KEYBOARD_MAP = {
    "a": "left",
    "left": "left",
    "d": "right",
    "right": "right",
    "w": "forward",
    "up": "forward",
    "space": "pickup",
    "q": "drop",
    "backspace": "drop",
    "e": "toggle",
    "t": "toggle",
    "return": "done",
    "enter": "done",
    "kp_enter": "done",
}


class PygameKeyboardPolicy:
    """Render MiniGrid frames into a pygame window and wait for key presses."""

    requires_pixels = True

    def __init__(
        self,
        env,
        *,
        window_title: str = "InfEnv Keyboard Play",
        fps: int = 30,
        scale: int = 3,
        cancel_event: Event | None = None,
    ):
        self.env = env
        self.window_title = window_title
        self.fps = fps
        self.scale = max(1, int(scale))
        self.cancel_event = cancel_event or Event()
        self._pygame = import_pygame()
        self._screen = None
        self._font = None
        self._clock = self._pygame.time.Clock()
        self._frame_size: tuple[int, int] | None = None
        self._closed = False
        self.cancelled = False
        self.last_reason = "keyboard policy"
        self.last_translated_action: str | None = None
        self.last_controller_action = None
        self.task: dict[str, Any] | None = None

    def reset(self, task: dict[str, Any]) -> None:
        self.task = task
        self.last_reason = "keyboard reset"
        self.last_translated_action = None
        self.last_controller_action = None
        self.cancelled = False
        self._closed = False

    def cancel(self) -> None:
        self.cancel_event.set()
        self.cancelled = True

    def act(self, obs: Any, info: dict[str, Any] | None = None) -> str:
        del obs
        info = info or {}
        frame = info.get("rendered_frame")
        if frame is None:
            frame = self.env.render()
        if frame is None:
            raise RuntimeError("keyboard policy requires rgb_array frames")

        frame_array = np.asarray(frame)
        self._ensure_window(frame_array, info)
        self._draw_frame(frame_array, info)

        while True:
            if self.cancel_event.is_set():
                self.cancelled = True
                self.last_reason = "keyboard cancelled"
                self.last_translated_action = "done"
                self.close()
                return "done"

            for event in self._pygame.event.get():
                if event.type == self._pygame.QUIT:
                    self.cancel()
                    self.last_reason = "keyboard window closed"
                    self.last_translated_action = "done"
                    self.close()
                    return "done"
                if event.type != self._pygame.KEYDOWN:
                    continue
                action = self._map_key(event.key)
                if action is None:
                    continue
                if action == "done" and self._is_cancel_key(event.key):
                    self.cancel()
                    self.last_reason = "keyboard cancelled"
                else:
                    self.last_reason = f"keyboard selected {action}"
                self.last_translated_action = action
                if action == "done":
                    self.close()
                return action

            self._draw_frame(frame_array, info)
            self._clock.tick(self.fps)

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
        self._font = None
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
        self._font = self._pygame.font.SysFont("monospace", max(12, 12 * self.scale // 2))
        self._frame_size = (int(frame.shape[1]), int(frame.shape[0]))

    def _draw_frame(self, frame: np.ndarray, info: dict[str, Any]) -> None:
        if self._screen is None:
            return

        surface = self._pygame.surfarray.make_surface(frame.swapaxes(0, 1))
        if self.scale != 1:
            surface = self._pygame.transform.scale(
                surface,
                (int(frame.shape[1] * self.scale), int(frame.shape[0] * self.scale)),
            )
        self._screen.blit(surface, (0, 0))
        self._draw_overlay(info, surface.get_height())
        self._pygame.display.flip()

    def _draw_overlay(self, info: dict[str, Any], surface_height: int) -> None:
        if self._screen is None or self._font is None:
            return

        overlay_lines = [
            f"Mission: {info.get('mission') or 'unknown'}",
            "Controls: W/Up forward | A/Left left | D/Right right | Space pickup | "
            "E/T toggle | Q/Backspace drop | Enter done | Esc quit",
        ]
        padding = 4
        overlay_height = len(overlay_lines) * (self._font.get_linesize() + 2) + padding * 2
        text_y = max(0, surface_height - overlay_height)
        overlay = self._pygame.Surface((self._screen.get_width(), overlay_height))
        overlay.set_alpha(180)
        overlay.fill((0, 0, 0))
        for index, line in enumerate(overlay_lines):
            rendered = self._font.render(line, True, (235, 235, 235))
            overlay.blit(rendered, (padding, padding + index * (self._font.get_linesize() + 2)))
        self._screen.blit(overlay, (0, text_y))

    def _map_key(self, key: Any) -> str | None:
        key_name = self._key_name(key)
        if key_name is None:
            return None
        if key_name in {"escape", "esc"}:
            return "done"
        if key_name == "h":
            return None
        return KEYBOARD_MAP.get(key_name)

    def _is_cancel_key(self, key: Any) -> bool:
        key_name = self._key_name(key)
        return key_name in {"escape", "esc"}

    def _key_name(self, key: Any) -> str | None:
        if isinstance(key, str):
            return key.lower()

        try:
            key_value = int(key)
        except (TypeError, ValueError):
            return None

        key_map = {
            getattr(self._pygame, "K_a", object()): "a",
            getattr(self._pygame, "K_d", object()): "d",
            getattr(self._pygame, "K_w", object()): "w",
            getattr(self._pygame, "K_q", object()): "q",
            getattr(self._pygame, "K_e", object()): "e",
            getattr(self._pygame, "K_t", object()): "t",
            getattr(self._pygame, "K_h", object()): "h",
            getattr(self._pygame, "K_LEFT", object()): "left",
            getattr(self._pygame, "K_RIGHT", object()): "right",
            getattr(self._pygame, "K_UP", object()): "up",
            getattr(self._pygame, "K_SPACE", object()): "space",
            getattr(self._pygame, "K_BACKSPACE", object()): "backspace",
            getattr(self._pygame, "K_RETURN", object()): "return",
            getattr(self._pygame, "K_KP_ENTER", object()): "kp_enter",
            getattr(self._pygame, "K_ESCAPE", object()): "escape",
        }
        return key_map.get(key_value)


KeyboardPolicy = PygameKeyboardPolicy

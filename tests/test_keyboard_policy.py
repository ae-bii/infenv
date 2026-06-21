from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np

from infenv.policy_factory import make_policy
from infenv.policies.keyboard_policy import KEYBOARD_MAP
from infenv.policies.keyboard_policy import PygameKeyboardPolicy


class FakeEvent:
    def __init__(self, event_type: int, key: int | None = None):
        self.type = event_type
        self.key = key


class FakeSurface:
    def __init__(self, size: tuple[int, int]):
        self._width, self._height = size

    def blit(self, *_args, **_kwargs) -> None:
        return None

    def fill(self, *_args, **_kwargs) -> None:
        return None

    def set_alpha(self, *_args, **_kwargs) -> None:
        return None

    def get_width(self) -> int:
        return self._width

    def get_height(self) -> int:
        return self._height


class FakeFont:
    def get_linesize(self) -> int:
        return 12

    def render(self, *_args, **_kwargs) -> FakeSurface:
        return FakeSurface((40, 12))


class FakeClock:
    def tick(self, *_args, **_kwargs) -> None:
        return None


class FakePygame:
    KEYDOWN = 1
    QUIT = 2
    K_a = 10
    K_d = 11
    K_w = 12
    K_q = 13
    K_e = 14
    K_t = 15
    K_h = 16
    K_LEFT = 17
    K_RIGHT = 18
    K_UP = 19
    K_SPACE = 20
    K_BACKSPACE = 21
    K_RETURN = 22
    K_KP_ENTER = 23
    K_ESCAPE = 24

    def __init__(self):
        self.events: list[FakeEvent] = []
        self.caption = ""
        self.mode = None
        self.quit_called = False
        self.display_quit_called = False

        self.display = SimpleNamespace(
            set_mode=self._set_mode,
            set_caption=self._set_caption,
            quit=self._display_quit,
            flip=lambda: None,
        )
        self.Surface = lambda size: FakeSurface(size)
        self.surfarray = SimpleNamespace(make_surface=lambda _array: FakeSurface((7, 7)))
        self.transform = SimpleNamespace(scale=lambda surface, size: FakeSurface(size))
        self.font = SimpleNamespace(SysFont=lambda *_args, **_kwargs: FakeFont())
        self.time = SimpleNamespace(Clock=lambda: FakeClock())
        self.event = SimpleNamespace(get=self._get_events)

    def init(self) -> None:
        return None

    def quit(self) -> None:
        self.quit_called = True

    def _set_mode(self, size: tuple[int, int]) -> FakeSurface:
        self.mode = size
        return FakeSurface(size)

    def _set_caption(self, caption: str) -> None:
        self.caption = caption

    def _get_events(self) -> list[FakeEvent]:
        events = list(self.events)
        self.events.clear()
        return events

    def _display_quit(self) -> None:
        self.display_quit_called = True

    def push_key(self, key: int) -> None:
        self.events.append(FakeEvent(self.KEYDOWN, key))

    def push_quit(self) -> None:
        self.events.append(FakeEvent(self.QUIT))


class DummyEnv:
    def __init__(self):
        self.action_space = SimpleNamespace(sample=lambda: 2)
        self.closed = False
        self.frame = np.zeros((4, 4, 3), dtype=np.uint8)

    def render(self):
        return self.frame

    def close(self):
        self.closed = True


def test_keyboard_policy_key_mapping(monkeypatch) -> None:
    fake_pygame = FakePygame()
    monkeypatch.setitem(sys.modules, "pygame", fake_pygame)

    env = DummyEnv()
    policy = PygameKeyboardPolicy(env, scale=1)

    for key, expected_action in [
        (fake_pygame.K_w, "forward"),
        (fake_pygame.K_UP, "forward"),
        (fake_pygame.K_a, "left"),
        (fake_pygame.K_LEFT, "left"),
        (fake_pygame.K_d, "right"),
        (fake_pygame.K_RIGHT, "right"),
        (fake_pygame.K_SPACE, "pickup"),
        (fake_pygame.K_e, "toggle"),
        (fake_pygame.K_q, "drop"),
        (fake_pygame.K_BACKSPACE, "drop"),
        (fake_pygame.K_RETURN, "done"),
    ]:
        fake_pygame.push_key(key)
        assert policy.act(None, info={"rendered_frame": env.render()}) == expected_action

    assert fake_pygame.quit_called is True
    assert fake_pygame.display_quit_called is True
    assert KEYBOARD_MAP["w"] == "forward"


def test_policy_factory_returns_keyboard_policy(monkeypatch) -> None:
    fake_pygame = FakePygame()
    monkeypatch.setitem(sys.modules, "pygame", fake_pygame)

    env = DummyEnv()
    policy = make_policy("keyboard", env=env, llm_provider="mock", model="ignored")

    assert isinstance(policy, PygameKeyboardPolicy)


def test_keyboard_policy_escape_cancels(monkeypatch) -> None:
    fake_pygame = FakePygame()
    monkeypatch.setitem(sys.modules, "pygame", fake_pygame)

    env = DummyEnv()
    policy = PygameKeyboardPolicy(env, scale=1)
    fake_pygame.push_key(fake_pygame.K_ESCAPE)

    assert policy.act(None, info={"rendered_frame": env.render()}) == "done"
    assert policy.cancelled is True
    assert fake_pygame.quit_called is True
    assert fake_pygame.display_quit_called is True


def test_keyboard_policy_window_close_cancels(monkeypatch) -> None:
    fake_pygame = FakePygame()
    monkeypatch.setitem(sys.modules, "pygame", fake_pygame)

    env = DummyEnv()
    policy = PygameKeyboardPolicy(env, scale=1)
    fake_pygame.push_quit()

    assert policy.act(None, info={"rendered_frame": env.render()}) == "done"
    assert policy.cancelled is True
    assert fake_pygame.quit_called is True
    assert fake_pygame.display_quit_called is True


def test_keyboard_policy_close_is_idempotent(monkeypatch) -> None:
    fake_pygame = FakePygame()
    monkeypatch.setitem(sys.modules, "pygame", fake_pygame)

    env = DummyEnv()
    policy = PygameKeyboardPolicy(env, scale=1)

    policy.close()
    policy.close()

    assert fake_pygame.quit_called is True
    assert fake_pygame.display_quit_called is True

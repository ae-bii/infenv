from __future__ import annotations

import io
import time

from infenv.progress import BatchProgressDisplay, progress_enabled, track
from infenv.progress import spinner


def test_progress_can_be_disabled(monkeypatch) -> None:
    monkeypatch.setenv("INFENV_NO_PROGRESS", "1")

    assert progress_enabled() is False
    assert list(track([1, 2, 3], desc="x")) == [1, 2, 3]


def test_progress_tracks_items_when_enabled(monkeypatch) -> None:
    monkeypatch.delenv("INFENV_NO_PROGRESS", raising=False)
    monkeypatch.setenv("CI", "false")

    assert list(track([1, 2], desc="x", disable=False)) == [1, 2]


def test_spinner_writes_frames(monkeypatch) -> None:
    buffer = io.StringIO()
    monkeypatch.setattr("infenv.progress.sys.stderr", buffer)

    with spinner("waiting for planner response", disable=False, interval=0.001):
        time.sleep(0.005)

    output = buffer.getvalue()
    assert "waiting for planner response" in output
    assert any(
        frame in output for frame in ("⠋ ", "⠙ ", "⠹ ", "⠸ ", "⠼ ", "⠴ ", "⠦ ", "⠧ ", "⠇ ", "⠏ ")
    )


def test_batch_progress_display_updates_global_and_child_bars(monkeypatch) -> None:
    bars: list[FakeTqdm] = []

    class FakeTqdm:
        def __init__(self, *args, **kwargs) -> None:
            self.total = kwargs["total"]
            self.desc = kwargs["desc"]
            self.position = kwargs["position"]
            self.n = 0
            self.postfix = ""
            self.closed = False
            bars.append(self)

        def set_postfix_str(self, value: str) -> None:
            self.postfix = value

        def set_description_str(self, value: str) -> None:
            self.desc = value

        def update(self, delta: int) -> None:
            self.n += delta

        def refresh(self) -> None:
            return

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr("infenv.progress.tqdm", FakeTqdm)

    display = BatchProgressDisplay(total_jobs=2, max_steps=5, disable=False)
    display.register_job(0, "door_key seed=0")
    callback = display.callback_for(0)
    callback({"type": "planner_started"})
    callback({"type": "step_finished", "step": 0, "action": "forward", "reward": 0.0})
    callback({"type": "run_finished", "steps": 1, "total_reward": 1.0, "success": True})
    display.finish_job("done")
    display.close()

    assert len(bars) == 2
    global_bar, child_bar = bars
    assert global_bar.n == 1
    assert global_bar.postfix == "done"
    assert child_bar.desc == "[door_key seed=0] ok"
    assert child_bar.postfix == "steps=1 r=1.00"
    assert child_bar.n == 1
    assert global_bar.closed is True
    assert child_bar.closed is True

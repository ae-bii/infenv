from __future__ import annotations

import io
import time

from infenv.progress import progress_enabled, track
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

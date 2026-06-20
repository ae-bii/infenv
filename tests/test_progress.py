from __future__ import annotations

from infenv.progress import progress_enabled, track


def test_progress_can_be_disabled(monkeypatch) -> None:
    monkeypatch.setenv("INFENV_NO_PROGRESS", "1")

    assert progress_enabled() is False
    assert list(track([1, 2, 3], desc="x")) == [1, 2, 3]


def test_progress_tracks_items_when_enabled(monkeypatch) -> None:
    monkeypatch.delenv("INFENV_NO_PROGRESS", raising=False)
    monkeypatch.setenv("CI", "false")

    assert list(track([1, 2], desc="x", disable=False)) == [1, 2]

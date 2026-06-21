from __future__ import annotations

from pathlib import Path

from infenv.tui import startup_help_text


def test_tui_startup_text_mentions_generate_run_and_keyboard() -> None:
    text = startup_help_text(Path("outputs/tui_20260620_000000"))

    assert "/generate" in text
    assert "/run keyboard" in text
    assert "/list templates" in text
    assert "outputs/tui_" in text
    assert "pygame window" in text

from __future__ import annotations

import infenv.__main__ as infenv_main


def test_no_arg_main_does_not_launch_tui(monkeypatch) -> None:
    calls: list[list[str]] = []

    def fake_main(argv: list[str] | None = None) -> int:
        calls.append(list(argv or []))
        return 0

    monkeypatch.setattr(infenv_main, "main", fake_main)

    exit_code = infenv_main.run([])

    assert exit_code == 0
    assert calls == [["--help"]]

from __future__ import annotations

from pathlib import Path


def test_agents_md_does_not_contain_stale_guidance() -> None:
    text = Path("AGENTS.md").read_text(encoding="utf-8")

    assert "python -m infenv tui" in text
    assert "python -m infenv --help" in text
    assert "--llm-provider mock" in text
    assert "python -m infenv launches the tui" not in text.lower()
    assert "solve" not in text.lower()
    assert "scripts/run_demo.py" not in text

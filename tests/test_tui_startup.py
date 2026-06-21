from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from typing import cast

import pytest
from rich.spinner import Spinner
from rich.text import Text
from textual.app import App

from infenv.artifacts import write_json
from infenv.specs import ResolvedEnvSpec
from infenv.specs import TaskSpec
from infenv.tui import OutputLog
from infenv.tui import _keyboard_run_command
from infenv.tui import _run_keyboard_child_process
from infenv.tui import render_artifact_panel_text
from infenv.tui import render_config_panel_text
from infenv.tui import render_environment_panel_text
from infenv.tui import format_output_message
from infenv.tui import format_status_message
from infenv.tui import render_structured_event
from infenv.tui import startup_help_text


def test_tui_startup_text_mentions_pygame_keyboard_window() -> None:
    text = startup_help_text(Path("outputs/tui_20260620_000000"))

    assert text.plain.startswith("InfEnv ready.")
    assert "/generate" in text.plain
    assert "/run keyboard" in text.plain
    assert "pygame window" in text.plain
    assert "Esc / window close stop." in text.plain
    assert any("bright_cyan" in str(span.style) for span in text.spans)
    assert any("magenta" in str(span.style) for span in text.spans)


def test_format_output_message_preserves_plain_text() -> None:
    rendered = format_output_message("plain help text")

    assert rendered.plain == "plain help text"
    assert rendered.spans == []


def test_format_status_message_adds_spinner_prefix_when_busy() -> None:
    idle = format_status_message("Parsing command...", busy=False)
    busy_first = format_status_message("Parsing command...", busy=True, frame_index=0)
    busy_last = format_status_message("Parsing command...", busy=True, frame_index=3)

    assert isinstance(idle, Text)
    assert idle.plain == "Parsing command..."
    assert idle.spans == []
    assert isinstance(busy_first, Spinner)
    assert isinstance(busy_last, Spinner)
    assert busy_first.name == "dots"
    assert isinstance(busy_first.text, Text)
    assert busy_first.text.plain == "Parsing command..."
    assert busy_first.style == "bright_cyan"
    assert busy_last.name == "dots"


def test_right_panel_renderers_apply_explicit_colors() -> None:
    task = TaskSpec(
        prompt="build a maze",
        mission="reach the goal",
        template="custom",
    )
    resolved = ResolvedEnvSpec(
        template="custom",
        mission="reach the goal",
        seed=7,
        task=task,
        env_id="MiniGrid-Custom-v0",
        kwargs={},
    )

    config = render_config_panel_text()
    environment = render_environment_panel_text(task, resolved)
    artifact = render_artifact_panel_text(
        Path("/tmp/infenv-demo"), preview_exists=True, animation_path="/tmp/run.mp4"
    )

    assert config.plain
    assert (
        environment.plain
        == "Prompt: build a maze\nTemplate: custom\nEnv: MiniGrid-Custom-v0\nMode: stock MiniGrid env\nMission: reach the goal"
    )
    assert artifact.plain.startswith("Last output: /tmp/infenv-demo")
    assert any("cyan" in str(span.style) for span in config.spans)
    assert any("magenta" in str(span.style) for span in environment.spans)
    assert any("bright_cyan" in str(span.style) for span in artifact.spans)


def test_output_log_renders_plain_and_structured_lines_without_markdown_noise() -> None:
    class TestApp(App[None]):
        def compose(self):
            yield OutputLog(id="command-log")

    async def scenario() -> None:
        app = TestApp()
        async with app.run_test(size=(100, 24)):
            log = app.query_one("#command-log", OutputLog)
            assert log.allow_select is True
            log.write("plain help text")
            log.write(render_structured_event("generated", template="door_key", env="MiniGrid"))

            assert len(log.lines) >= 3

            plain_line = log.lines[0]
            structured_line = log.lines[1]

            assert plain_line.text == "plain help text"
            assert plain_line._segments[0].style is None

            assert structured_line.text == "event: generated"
            assert structured_line._segments[0].style is not None

    asyncio.run(scenario())


def test_output_log_action_copy_uses_selection_and_clipboard() -> None:
    copied: list[str] = []

    fake_self = SimpleNamespace(
        screen=SimpleNamespace(get_selected_text=lambda: "selected text"),
        app=SimpleNamespace(copy_to_clipboard=copied.append),
    )

    OutputLog.action_copy(cast(Any, fake_self))

    assert copied == ["selected text"]


def test_keyboard_run_command_targets_cli_keyboard_mode(tmp_path: Path) -> None:
    save_dir = tmp_path / "run_001"
    resolved_env_spec = save_dir / "resolved_env_spec.json"

    command = _keyboard_run_command(
        save_dir=save_dir,
        resolved_env_spec=resolved_env_spec,
        llm_provider="mock",
        navigator_model="deepseek-v4-flash",
    )

    assert command[:3] == [sys.executable, "-m", "infenv"]
    assert command[3:5] == ["run", "--save-dir"]
    assert command[5] == str(save_dir)
    assert "--resolved-env-spec" in command
    assert command[command.index("--resolved-env-spec") + 1] == str(resolved_env_spec)
    assert command[command.index("--policy") + 1] == "keyboard"
    assert command[command.index("--llm-provider") + 1] == "mock"
    assert command[command.index("--model") + 1] == "deepseek-v4-flash"
    assert "--no-progress" in command


def test_keyboard_child_process_reads_artifacts_and_stdout(monkeypatch, tmp_path: Path) -> None:
    commands: list[list[str]] = []

    def fake_run(command, **kwargs):
        commands.append(command)
        save_dir = Path(command[command.index("--save-dir") + 1])
        write_json(
            save_dir / "run_result.json",
            {
                "steps": 2,
                "total_reward": 1.5,
                "cancelled": False,
                "animation_mp4": "",
                "animation_gif": "",
            },
        )
        write_json(save_dir / "trace.json", [])
        return SimpleNamespace(returncode=0, stdout="policy: keyboard\nsteps: 2\n", stderr="")

    monkeypatch.setattr("infenv.tui.subprocess.run", fake_run)
    monkeypatch.setattr("infenv.tui.sys.executable", "/usr/bin/python3")

    task = TaskSpec(prompt="demo", mission="demo", template="empty")
    resolved = ResolvedEnvSpec(
        template="empty",
        mission="demo",
        seed=0,
        task=task,
        env_id="MiniGrid-Empty-5x5-v0",
        kwargs={},
    )

    result, save_dir, stdout, stderr = _run_keyboard_child_process(
        resolved,
        session_dir=tmp_path,
        artifact_counter=iter([1]),
        llm_provider="mock",
        navigator_model="ignored",
    )

    assert commands[0][0] == "/usr/bin/python3"
    assert save_dir.name == "run_001"
    assert result["steps"] == 2
    assert stdout.startswith("policy: keyboard")
    assert stderr == ""
    assert (save_dir / "resolved_env_spec.json").exists()


def test_keyboard_child_process_failure_includes_child_output(monkeypatch, tmp_path: Path) -> None:
    def fake_run(command, **kwargs):
        save_dir = Path(command[command.index("--save-dir") + 1])
        save_dir.mkdir(parents=True, exist_ok=True)
        return SimpleNamespace(returncode=1, stdout="policy: keyboard\n", stderr="boom")

    monkeypatch.setattr("infenv.tui.subprocess.run", fake_run)
    monkeypatch.setattr("infenv.tui.sys.executable", "/usr/bin/python3")

    task = TaskSpec(prompt="demo", mission="demo", template="empty")
    resolved = ResolvedEnvSpec(
        template="empty",
        mission="demo",
        seed=0,
        task=task,
        env_id="MiniGrid-Empty-5x5-v0",
        kwargs={},
    )

    with pytest.raises(RuntimeError) as exc_info:
        _run_keyboard_child_process(
            resolved,
            session_dir=tmp_path,
            artifact_counter=iter([1]),
            llm_provider="mock",
            navigator_model="ignored",
        )

    message = str(exc_info.value)
    assert "keyboard subprocess failed with exit code 1" in message
    assert "policy: keyboard" in message
    assert "boom" in message

"""Interactive TUI for the InfEnv harness."""

from __future__ import annotations

import importlib
import itertools
import os
import queue
import re
import secrets
import textwrap
from datetime import datetime
from pathlib import Path
from threading import Event
from typing import Any
from typing import Callable
from typing import Literal

from infenv.actions import VALID_ACTION_NAMES
from infenv.artifacts import save_frame
from infenv.artifacts import write_json
from infenv.artifacts import write_text
from infenv.command_parser import command_help_lines
from infenv.command_parser import parse_command
from infenv.command_parser import slash_command_suggestions
from infenv.commands import HarnessCommand
from infenv.compiler import compile_task
from infenv.config import apply_llm_config
from infenv.config import current_llm_config
from infenv.config import save_current_config_to_dotenv
from infenv.llm import default_navigator_model
from infenv.llm import default_planner_model
from infenv.llm import make_llm_client
from infenv.planner import make_planner
from infenv.policy_factory import make_policy
from infenv.runner import PolicyRunner
from infenv.runtime import MiniGridRuntime
from infenv.specs import ResolvedEnvSpec
from infenv.specs import TaskSpec


def startup_help_text(session_dir: Path) -> str:
    """Return the initial onboarding text shown when the TUI starts."""

    return "\n".join(
        [
            "InfEnv ready.",
            "",
            "Workflow:",
            "1. Generate an environment:",
            "   /generate a door key task with a locked red door, a red key, and a goal behind the door",
            "",
            "2. Run a policy:",
            "   /run llm",
            "   /run mock",
            "   /run random",
            "   /run keyboard",
            "",
            "3. List options:",
            "   /list templates",
            "   /list envs",
            "",
            "4. Configure LLM:",
            "   /config provider=mock",
            "   /config provider=openai api_key=...",
            "",
            f"Artifacts will be written under: {session_dir}",
            "",
            "Keyboard play uses a separate pygame window: W/↑ forward, A/← left, "
            "D/→ right, Space pickup, E/T toggle, Q/Backspace drop, Enter done, Esc quit.",
        ]
    )


def run_tui() -> int:
    """Launch the default interactive TUI."""

    try:
        textual_app = importlib.import_module("textual.app")
        textual_binding = importlib.import_module("textual.binding")
        textual_containers = importlib.import_module("textual.containers")
        textual_widgets = importlib.import_module("textual.widgets")
        textual_option_list = importlib.import_module("textual.widgets.option_list")
    except ModuleNotFoundError:  # pragma: no cover
        return _run_rich_tui()

    App = getattr(textual_app, "App")
    Binding = getattr(textual_binding, "Binding")
    Horizontal = getattr(textual_containers, "Horizontal")
    Vertical = getattr(textual_containers, "Vertical")
    Footer = getattr(textual_widgets, "Footer")
    Header = getattr(textual_widgets, "Header")
    Input = getattr(textual_widgets, "Input")
    OptionList = getattr(textual_widgets, "OptionList")
    TextArea = getattr(textual_widgets, "TextArea")
    Static = getattr(textual_widgets, "Static")
    Option = getattr(textual_option_list, "Option")

    class CommandInput(Input):
        BINDINGS = [
            *Input.BINDINGS,
            Binding("up", "history_prev", show=False),
            Binding("down", "history_next", show=False),
            Binding("tab", "suggestion_next", show=False),
            Binding("shift+tab", "suggestion_prev", show=False),
            Binding("escape", "dismiss_suggestions", show=False),
        ]

        def __init__(
            self,
            *,
            history_prev: Callable[[str], str],
            history_next: Callable[[str], str],
            suggestion_next: Callable[[], bool],
            suggestion_prev: Callable[[], bool],
            suggestion_accept: Callable[[], bool],
            suggestion_hide: Callable[[], bool],
            **kwargs: Any,
        ):
            super().__init__(**kwargs)
            self._history_prev = history_prev
            self._history_next = history_next
            self._suggestion_next = suggestion_next
            self._suggestion_prev = suggestion_prev
            self._suggestion_accept = suggestion_accept
            self._suggestion_hide = suggestion_hide

        def action_history_prev(self) -> None:
            if self._suggestion_prev():
                return
            self.value = self._history_prev(self.value)
            self.cursor_position = len(self.value)

        def action_history_next(self) -> None:
            if self._suggestion_next():
                return
            self.value = self._history_next(self.value)
            self.cursor_position = len(self.value)

        def action_suggestion_next(self) -> None:
            self._suggestion_next()

        def action_suggestion_prev(self) -> None:
            self._suggestion_prev()

        def action_dismiss_suggestions(self) -> None:
            self._suggestion_hide()

        async def action_submit(self) -> None:
            if self._suggestion_accept():
                return
            await super().action_submit()

    class OutputLog(TextArea):
        def __init__(self, **kwargs: Any):
            super().__init__(
                text="",
                soft_wrap=True,
                read_only=True,
                show_cursor=False,
                show_line_numbers=False,
                compact=True,
                highlight_cursor_line=False,
                **kwargs,
            )

        def write(self, message: str) -> None:
            if not message:
                return
            text = message if message.endswith("\n") else f"{message}\n"
            self.insert(text, self.document.end, maintain_selection_offset=False)
            self.scroll_end(animate=False, immediate=True, x_axis=False)

        def write_line(self, message: str) -> None:
            self.write(message)

        def clear(self) -> None:
            self.text = ""

    class InfEnvTUI(App[None]):
        CSS = """
        Screen {
            background: transparent;
            color: #cdd6f4;
        }
        Header {
            background: transparent;
            color: #cdd6f4;
        }
        Footer {
            background: transparent;
            color: #bac2de;
        }
        #body {
            height: 1fr;
            background: transparent;
        }
        #left {
            width: 2fr;
            background: transparent;
        }
        #right {
            width: 1fr;
            background: transparent;
        }
        .panel {
            border: round #89b4fa;
            background: transparent;
            color: #cdd6f4;
            padding: 0 1;
        }
        #command-log {
            height: 1fr;
        }
        #command-options {
            height: auto;
            max-height: 9;
            margin-top: 1;
        }
        #command-input {
            margin-top: 1;
        }
        """

        BINDINGS = [("ctrl+c", "quit", "Quit")]

        def __init__(self) -> None:
            super().__init__()
            self.session_dir = Path("outputs") / f"tui_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            self.current_task: TaskSpec | None = None
            self.current_resolved: ResolvedEnvSpec | None = None
            self._artifact_counter = itertools.count(1)
            self._history: list[str] = []
            self._history_index: int | None = None
            self._history_draft = ""
            self._active_cancel_event: Event | None = None
            self._active_worker: Any | None = None
            self._manual_policy: TUIKeyboardPolicy | None = None
            self._pending_policy_override: Any | None = None

        def compose(self) -> Any:
            yield Header(show_clock=True)
            with Horizontal(id="body"):
                with Vertical(id="left"):
                    yield OutputLog(
                        id="command-log",
                        classes="panel",
                    )
                    yield OptionList(id="command-options", compact=True, classes="panel")
                    yield CommandInput(
                        placeholder="Type a command or natural language request",
                        id="command-input",
                        classes="panel",
                        history_prev=self._history_prev,
                        history_next=self._history_next,
                        suggestion_next=self._suggestion_next,
                        suggestion_prev=self._suggestion_prev,
                        suggestion_accept=self._suggestion_accept,
                        suggestion_hide=self._suggestion_hide,
                    )
                with Vertical(id="right"):
                    yield Static(self._config_text(), id="config-panel", classes="panel")
                    yield Static("No environment generated yet.", id="env-panel", classes="panel")
                    yield Static("No artifacts yet.", id="artifact-panel", classes="panel")
                    yield Static("Idle", id="status-panel", classes="panel")
            yield Footer()

        def on_mount(self) -> None:
            self.session_dir.mkdir(parents=True, exist_ok=True)
            self._set_suggestions_visible(False)
            self._log(startup_help_text(self.session_dir))
            self._focus_input()

        def on_input_changed(self, event: Any) -> None:
            if getattr(event.input, "id", "") != "command-input":
                return
            self._update_suggestions(event.value)

        def on_input_submitted(self, event: Any) -> None:
            text = event.value.strip()
            event.input.value = ""
            self._set_suggestions_visible(False)
            if text == "":
                if self._manual_policy is not None:
                    self._manual_policy.enqueue("done")
                    self._log("keyboard action queued: done")
                return
            if self._manual_policy is not None and text.lower() in VALID_ACTION_NAMES:
                action = text.lower()
                self._manual_policy.enqueue(action)
                self._log(f"keyboard action queued: {action}")
                self._focus_input()
                return
            self._push_history(text)
            self._log(f"> {text}")
            if text.startswith("/"):
                command = parse_command(
                    text,
                    llm_provider=os.environ.get("INFENV_LLM_PROVIDER", "openai"),
                    model=default_planner_model(),
                )
                self._handle_command(command)
                return
            self._start_command_worker(text)

        def on_option_list_option_selected(self, event: Any) -> None:
            if getattr(event.option_list, "id", "") != "command-options":
                return
            input_widget = self.query_one("#command-input", CommandInput)
            value = str(event.option.prompt)
            if value in {"/generate <prompt>", "/config KEY=value"}:
                value = value.split(" ", 1)[0] + " "
            input_widget.value = value
            input_widget.cursor_position = len(input_widget.value)
            self._set_suggestions_visible(False)
            input_widget.focus()

        def on_key(self, event: Any) -> None:
            key = str(event.key)
            if key in {"escape", "esc"} and self._suggestion_hide():
                event.stop()
                return
            if self._manual_policy is None:
                return
            action = {
                "w": "forward",
                "a": "left",
                "d": "right",
                "space": "pickup",
                "q": "drop",
                "e": "toggle",
            }.get(key)
            if action is None:
                return
            self._manual_policy.enqueue(action)
            self._log(f"keyboard action queued: {action}")
            event.stop()

        def _history_prev(self, current_value: str) -> str:
            if not self._history:
                return current_value
            if self._history_index is None:
                self._history_draft = current_value
                self._history_index = len(self._history) - 1
            else:
                self._history_index = max(0, self._history_index - 1)
            return self._history[self._history_index]

        def _history_next(self, current_value: str) -> str:
            if not self._history or self._history_index is None:
                return current_value
            if self._history_index >= len(self._history) - 1:
                self._history_index = None
                return self._history_draft
            self._history_index += 1
            return self._history[self._history_index]

        def _push_history(self, text: str) -> None:
            if not self._history or self._history[-1] != text:
                self._history.append(text)
            self._history_index = None
            self._history_draft = ""

        def _update_suggestions(self, text: str) -> None:
            options = self.query_one("#command-options", OptionList)
            stripped = text.strip()
            if not stripped.startswith("/"):
                options.clear_options()
                self._set_suggestions_visible(False)
                return

            lowered = stripped.lower()
            matches = [
                suggestion
                for suggestion in slash_command_suggestions()
                if suggestion.startswith(lowered) or lowered in suggestion
            ]
            if not matches:
                options.clear_options()
                self._set_suggestions_visible(False)
                return

            options.clear_options()
            options.add_options([Option(match) for match in matches])
            options.highlighted = 0
            self._set_suggestions_visible(True)

        def _set_suggestions_visible(self, visible: bool) -> None:
            options = self.query_one("#command-options", OptionList)
            options.display = visible

        def _suggestion_next(self) -> bool:
            options = self.query_one("#command-options", OptionList)
            if not options.display or options.option_count == 0:
                return False
            options.action_cursor_down()
            return True

        def _suggestion_prev(self) -> bool:
            options = self.query_one("#command-options", OptionList)
            if not options.display or options.option_count == 0:
                return False
            options.action_cursor_up()
            return True

        def _suggestion_accept(self) -> bool:
            options = self.query_one("#command-options", OptionList)
            if not options.display or options.option_count == 0:
                return False
            highlighted = options.highlighted
            if highlighted is None:
                return False
            selected = options.get_option_at_index(highlighted)
            input_widget = self.query_one("#command-input", CommandInput)
            value = str(selected.prompt)
            if value in {"/generate <prompt>", "/config KEY=value"}:
                value = value.split(" ", 1)[0] + " "
            input_widget.value = value
            input_widget.cursor_position = len(value)
            self._set_suggestions_visible(False)
            self._focus_input()
            return True

        def _suggestion_hide(self) -> bool:
            options = self.query_one("#command-options", OptionList)
            if not options.display:
                return False
            self._set_suggestions_visible(False)
            self._focus_input()
            return True

        def _handle_command(self, command: HarnessCommand) -> None:
            if command.action in {"show_help", "list_commands"}:
                self._log("\n".join(command_help_lines()))
                return
            if command.action == "list_templates":
                from infenv.catalog import list_templates

                self._log(_format_items(list_templates()))
                return
            if command.action == "list_envs":
                from infenv.catalog import list_env_ids

                self._log(_format_items(list_env_ids()))
                return
            if command.action == "configure_llm":
                if command.config is None:
                    self._log("No config changes detected.")
                    return
                changed = apply_llm_config(command.config)
                self._log(f"Updated config: {', '.join(sorted(changed))}")
                self._refresh_panels()
                return
            if command.action == "save_config":
                saved_path = save_current_config_to_dotenv()
                self._log(f"Saved config to {saved_path}")
                self._refresh_panels()
                return
            if command.action == "stop":
                self._stop_active_run()
                return
            if command.action == "exit":
                self.exit()
                return
            if command.action == "unsupported":
                self._log(command.reason or "Unsupported command.")
                return
            if command.action == "generate_environment":
                prompt, seed = _prepare_generate_request(command.prompt or command.raw_input)
                self._start_generate(prompt, seed=seed)
                return
            if command.action == "run_policy":
                self._start_run(command.policy or "llm")
                return

        def _start_command_worker(self, text: str) -> None:
            self._set_status("Parsing command...")
            self._log("Parsing command...")
            self.run_worker(
                lambda: self._command_worker(text),
                name="command",
                group="command",
                thread=True,
                exclusive=False,
                exit_on_error=False,
            )

        def _command_worker(self, text: str) -> None:
            try:
                command = parse_command(
                    text,
                    llm_provider=os.environ.get("INFENV_LLM_PROVIDER", "openai"),
                    model=default_planner_model(),
                )
                if command.action == "generate_environment":
                    prompt, seed = _prepare_generate_request(command.prompt or command.raw_input)
                    task, resolved, save_dir = _generate_artifacts(
                        prompt,
                        session_dir=self.session_dir,
                        artifact_counter=self._artifact_counter,
                        llm_provider=_current_provider(),
                        planner_model=default_planner_model(),
                        seed=seed,
                        progress_callback=lambda message: self.call_from_thread(self._log, message),
                    )
                    self.call_from_thread(self._finish_generate, task, resolved, save_dir)
                    return
            except Exception as exc:
                self.call_from_thread(self._set_status, "Command failed")
                self.call_from_thread(self._log, f"command failed: {type(exc).__name__}: {exc}")
                self.call_from_thread(self._focus_input)
                return

            self.call_from_thread(self._handle_command, command)
            self.call_from_thread(self._focus_input)

        def _start_generate(self, prompt: str, *, seed: int) -> None:
            self._set_status(f"Planning environment seed={seed} for: {prompt}")
            self._log(f"Queued generate command seed={seed}")
            self.run_worker(
                lambda: self._generate_worker(prompt, seed=seed),
                name="generate",
                group="generate",
                thread=True,
                exclusive=True,
                exit_on_error=False,
            )

        def _generate_worker(self, prompt: str, *, seed: int) -> None:
            try:
                task, resolved, save_dir = _generate_artifacts(
                    prompt,
                    session_dir=self.session_dir,
                    artifact_counter=self._artifact_counter,
                    llm_provider=_current_provider(),
                    planner_model=default_planner_model(),
                    seed=seed,
                    progress_callback=lambda message: self.call_from_thread(self._log, message),
                )
            except Exception as exc:
                self.call_from_thread(self._set_status, "Generate failed")
                self.call_from_thread(self._log, f"generate failed: {type(exc).__name__}: {exc}")
                return

            self.call_from_thread(self._finish_generate, task, resolved, save_dir)

        def _finish_generate(
            self,
            task: TaskSpec,
            resolved: ResolvedEnvSpec,
            save_dir: Path,
        ) -> None:
            self.current_task = task
            self.current_resolved = resolved
            self._set_status("Generate complete")
            self._log(f"Generated template={resolved.template} env={resolved.env_id}")
            self._set_env_panel(task, resolved)
            self._set_artifact_panel(save_dir, preview_exists=(save_dir / "preview.png").exists())

        def _start_run(self, policy_name: str) -> None:
            if self.current_resolved is None:
                self._log("No current environment. Generate one first.")
                return
            self._set_status(f"Running policy={policy_name}")
            self._log(f"Queued run command for policy={policy_name}")
            self._stop_active_run(silent=True)
            cancel_event = Event()
            self._active_cancel_event = cancel_event
            self._pending_policy_override = None
            self._active_worker = self.run_worker(
                lambda: self._run_worker(policy_name),
                name="run",
                group="run",
                thread=True,
                exclusive=True,
                exit_on_error=False,
            )

        def _run_worker(self, policy_name: str) -> None:
            resolved = self.current_resolved
            if resolved is None:
                self.call_from_thread(self._log, "No current environment. Generate one first.")
                return
            try:
                result, save_dir = _run_policy_artifacts(
                    resolved,
                    session_dir=self.session_dir,
                    artifact_counter=self._artifact_counter,
                    policy_name=policy_name,
                    llm_provider=_current_provider(),
                    navigator_model=default_navigator_model(),
                    policy_override=getattr(self, "_pending_policy_override", None),
                    cancel_event=self._active_cancel_event,
                    event_callback=lambda event: self.call_from_thread(
                        self._handle_runner_event, event
                    ),
                )
            except Exception as exc:
                self.call_from_thread(self._set_status, "Run failed")
                self.call_from_thread(self._log, f"run failed: {type(exc).__name__}: {exc}")
                self.call_from_thread(self._clear_active_run)
                return
            self.call_from_thread(self._finish_run, result, save_dir)

        def _finish_run(self, result: dict[str, Any], save_dir: Path) -> None:
            if result.get("cancelled"):
                self._set_status("Run stopped")
            else:
                self._set_status("Run complete")
            self._log(f"Run finished steps={result['steps']} reward={result['total_reward']:.2f}")
            self._set_artifact_panel(
                save_dir,
                preview_exists=(save_dir / "preview.png").exists(),
                animation_path=result.get("animation_mp4") or result.get("animation_gif"),
            )
            self._clear_active_run()
            self._focus_input()

        def _handle_runner_event(self, event: dict[str, Any]) -> None:
            event_type = event.get("type")
            if event_type == "run_started":
                self._log(f"Run started env={event.get('env_id')} template={event.get('template')}")
                return
            if event_type == "step_started":
                self._set_status(f"Step {event.get('step')} in progress")
                observation_text = event.get("observation_text")
                if isinstance(observation_text, str) and observation_text.strip():
                    self._log(observation_text)
                return
            if event_type == "remote_call_started":
                self._log(f"Waiting for navigator response at step {event.get('step')}")
                self._set_status("Waiting for navigator")
                return
            if event_type == "step_finished":
                self._log(
                    "step="
                    f"{event.get('step')} action={event.get('action')} "
                    f"reward={event.get('reward')} pos={event.get('agent_position')} "
                    f"reason={event.get('llm_reason') or ''} "
                    f"intent={event.get('llm_intent') or ''}".rstrip()
                )
                return
            if event_type == "run_failed":
                self._log(f"Run failed: {event.get('error')}")
                return
            if event_type == "run_cancelled":
                self._log(f"Run stopped after {event.get('steps')} steps")
                return
            if event_type == "run_finished":
                self._log(
                    f"Run summary steps={event.get('steps')} reward={event.get('total_reward')}"
                )

        def _stop_active_run(self, *, silent: bool = False) -> None:
            if self._active_cancel_event is None:
                if not silent:
                    self._log("No policy is running.")
                return
            self._active_cancel_event.set()
            if self._manual_policy is not None:
                self._manual_policy.cancel()
            if not silent:
                self._set_status("Stopping...")
                self._log("Run stopped")
            self._manual_policy = None
            self._focus_input()

        def _clear_active_run(self) -> None:
            self._active_cancel_event = None
            self._active_worker = None
            self._manual_policy = None
            self._pending_policy_override = None

        def _set_env_panel(self, task: TaskSpec, resolved: ResolvedEnvSpec) -> None:
            scene_text = "custom scene" if resolved.scene is not None else "stock MiniGrid env"
            content = "\n".join(
                [
                    f"Prompt: {task.prompt}",
                    f"Template: {resolved.template}",
                    f"Env: {resolved.env_id}",
                    f"Mode: {scene_text}",
                    f"Mission: {task.mission}",
                ]
            )
            self.query_one("#env-panel", Static).update(_wrap_text(content))

        def _set_artifact_panel(
            self,
            save_dir: Path,
            *,
            preview_exists: bool,
            animation_path: str | None = None,
        ) -> None:
            preview_text = str(save_dir / "preview.png") if preview_exists else "none"
            content = "\n".join(
                [
                    f"Last output: {save_dir}",
                    f"Preview: {preview_text}",
                    f"Animation: {animation_path or 'none'}",
                    f"Trace: {save_dir / 'trace.json'}",
                ]
            )
            self.query_one("#artifact-panel", Static).update(_wrap_text(content))

        def _refresh_panels(self) -> None:
            self.query_one("#config-panel", Static).update(self._config_text())

        def _config_text(self) -> str:
            config = current_llm_config()
            lines = [f"{key}: {value}" for key, value in config.items()]
            return _wrap_text("\n".join(lines))

        def _set_status(self, text: str) -> None:
            self.query_one("#status-panel", Static).update(_wrap_text(text))

        def _log(self, message: str) -> None:
            self.query_one("#command-log", OutputLog).write(message)

        def _focus_input(self) -> None:
            self.query_one("#command-input", CommandInput).focus()

    app = InfEnvTUI()
    app.run()
    return 0


def _run_rich_tui() -> int:
    """Fallback interactive harness when Textual is unavailable."""

    from rich.console import Console

    console = Console()
    session_dir = Path("outputs") / f"tui_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    session_dir.mkdir(parents=True, exist_ok=True)
    current_task: TaskSpec | None = None
    current_resolved: ResolvedEnvSpec | None = None
    artifact_counter = itertools.count(1)

    def log(message: str) -> None:
        console.print(message)

    log(startup_help_text(session_dir))
    while True:
        raw_input = console.input("[bold cyan]infenv> [/]")
        command = parse_command(
            raw_input,
            llm_provider=os.environ.get("INFENV_LLM_PROVIDER", "openai"),
            model=default_planner_model(),
        )
        if command.action in {"show_help", "list_commands"}:
            log("\n".join(command_help_lines()))
            continue
        if command.action == "list_templates":
            from infenv.catalog import list_templates

            log(_format_items(list_templates()))
            continue
        if command.action == "list_envs":
            from infenv.catalog import list_env_ids

            log(_format_items(list_env_ids()))
            continue
        if command.action == "configure_llm":
            if command.config is None:
                log("No config changes detected.")
            else:
                changed = apply_llm_config(command.config)
                log(f"Updated config: {', '.join(sorted(changed))}")
            continue
        if command.action == "save_config":
            log(f"Saved config to {save_current_config_to_dotenv()}")
            continue
        if command.action == "stop":
            log("No policy is running in fallback mode.")
            continue
        if command.action == "unsupported":
            log(command.reason or "Unsupported command.")
            continue
        if command.action == "exit":
            return 0
        if command.action == "generate_environment":
            prompt, seed = _prepare_generate_request(command.prompt or command.raw_input)
            current_task, current_resolved, save_dir = _generate_artifacts(
                prompt,
                session_dir=session_dir,
                artifact_counter=artifact_counter,
                llm_provider=_current_provider(),
                planner_model=default_planner_model(),
                seed=seed,
                progress_callback=log,
            )
            log(f"artifacts: {save_dir}")
            log(f"current mission: {current_task.mission}")
            continue
        if command.action == "run_policy":
            if current_resolved is None:
                log("No current environment. Generate one first.")
                continue
            _, save_dir = _run_policy_artifacts(
                current_resolved,
                session_dir=session_dir,
                artifact_counter=artifact_counter,
                policy_name=command.policy or "llm",
                llm_provider=_current_provider(),
                navigator_model=default_navigator_model(),
                policy_override=None,
                cancel_event=None,
                event_callback=_log_rich_runner_event(log),
            )
            log(f"artifacts: {save_dir}")


class TUIKeyboardPolicy:
    """Queue-backed keyboard policy for Textual key events."""

    def __init__(self, cancel_event: Event):
        self.cancel_event = cancel_event
        self.actions: queue.Queue[str] = queue.Queue()
        self.last_reason = "keyboard policy"

    def reset(self, task: dict[str, Any]) -> None:
        del task
        self.last_reason = "keyboard reset"

    def enqueue(self, action: str) -> None:
        self.actions.put(action)

    def cancel(self) -> None:
        self.cancel_event.set()
        self.actions.put("done")

    def act(self, obs: Any, info: dict[str, Any] | None = None) -> str:
        del obs, info
        while not self.cancel_event.is_set():
            try:
                action = self.actions.get(timeout=0.1)
            except queue.Empty:
                continue
            self.last_reason = f"keyboard selected {action}"
            return action
        self.last_reason = "keyboard cancelled"
        return "done"


def _generate_artifacts(
    prompt: str,
    *,
    session_dir: Path,
    artifact_counter,
    llm_provider: Literal["openai", "mock"],
    planner_model: str,
    seed: int,
    progress_callback: Callable[[str], None],
) -> tuple[TaskSpec, ResolvedEnvSpec, Path]:
    save_dir = session_dir / f"generate_{next(artifact_counter):03d}"
    save_dir.mkdir(parents=True, exist_ok=True)
    progress_callback(
        f"Planning environment seed={seed} with model={planner_model} provider={llm_provider}"
    )
    llm = make_llm_client(llm_provider, planner_model, role="planner")
    planner = make_planner(llm_provider, llm)
    task = planner.plan(prompt, seed=seed)
    resolved = compile_task(task)
    write_text(save_dir / "command.txt", prompt + "\n")
    write_json(save_dir / "task_spec.json", task)
    write_json(save_dir / "resolved_env_spec.json", resolved)
    env = MiniGridRuntime(resolved, obs_mode="text")
    try:
        env.reset()
        frame = env.render()
        if frame is not None:
            save_frame(save_dir / "preview.png", frame)
    finally:
        env.close()
    return task, resolved, save_dir


def _run_policy_artifacts(
    resolved: ResolvedEnvSpec,
    *,
    session_dir: Path,
    artifact_counter,
    policy_name: str,
    llm_provider: Literal["openai", "mock"],
    navigator_model: str,
    policy_override: Any | None,
    cancel_event: Event | None,
    event_callback: Callable[[dict[str, Any]], None] | None,
) -> tuple[dict[str, Any], Path]:
    save_dir = session_dir / f"run_{next(artifact_counter):03d}"
    save_dir.mkdir(parents=True, exist_ok=True)
    env = MiniGridRuntime(resolved, obs_mode="text")
    try:
        policy = policy_override or make_policy(
            policy_name,
            env=env,
            llm_provider=llm_provider,
            model=navigator_model,
            cancel_event=cancel_event,
        )
        runner = PolicyRunner(
            env,
            policy,
            max_steps=200,
            save_dir=save_dir,
            save_frames=True,
            show_progress=False,
            event_callback=event_callback,
            cancel_event=cancel_event,
        )
        result = runner.run()
    finally:
        env.close()
    return result, save_dir


def _log_rich_runner_event(
    log: Callable[[str], None],
) -> Callable[[dict[str, Any]], None]:
    def callback(event: dict[str, Any]) -> None:
        event_type = event.get("type")
        if event_type == "step_started":
            observation_text = event.get("observation_text")
            if isinstance(observation_text, str) and observation_text.strip():
                log(observation_text)
        if event_type == "remote_call_started":
            log(f"Waiting for navigator response at step {event.get('step')}")
        elif event_type == "step_finished":
            log(
                "step="
                f"{event.get('step')} action={event.get('action')} "
                f"reward={event.get('reward')} pos={event.get('agent_position')} "
                f"reason={event.get('llm_reason') or ''} "
                f"intent={event.get('llm_intent') or ''}".rstrip()
            )
        elif event_type == "run_started":
            log(f"Run started env={event.get('env_id')}")
        elif event_type == "run_finished":
            log(f"Run finished steps={event.get('steps')} reward={event.get('total_reward')}")
        elif event_type == "run_failed":
            log(f"Run failed: {event.get('error')}")
        elif event_type == "run_cancelled":
            log(f"Run stopped after {event.get('steps')} steps")

    return callback


_GENERATE_SEED_PATTERN = re.compile(r"\bseed\b\s*[:=]?\s*(\d+)\b", re.IGNORECASE)


def _prepare_generate_request(text: str) -> tuple[str, int]:
    """Return a cleaned prompt and a seed for a TUI generate request."""

    prompt, explicit_seed = _extract_generate_seed(text)
    if prompt == "":
        raise ValueError("generate command is missing an environment description")
    return prompt, explicit_seed if explicit_seed is not None else _random_generate_seed()


def _extract_generate_seed(text: str) -> tuple[str, int | None]:
    match = _GENERATE_SEED_PATTERN.search(text)
    if match is None:
        return text.strip(), None

    seed = int(match.group(1))
    cleaned = _GENERATE_SEED_PATTERN.sub(" ", text, count=1)
    cleaned = " ".join(cleaned.split()).strip(" ,.;:-")
    return cleaned, seed


def _random_generate_seed() -> int:
    return secrets.randbelow(2**31)


def _format_items(items: list[str], *, line_width: int = 56) -> str:
    lines: list[str] = []
    current = ""
    for item in items:
        candidate = item if current == "" else f"{current}, {item}"
        if len(candidate) > line_width:
            if current:
                lines.append(current)
            current = item
        else:
            current = candidate
    if current:
        lines.append(current)
    return "\n".join(lines)


def _wrap_text(text: str, *, width: int = 42) -> str:
    wrapped_lines = [textwrap.fill(line, width=width) if line else "" for line in text.splitlines()]
    return "\n".join(wrapped_lines)


def _current_provider() -> Literal["openai", "mock"]:
    provider = os.environ.get("INFENV_LLM_PROVIDER", "openai")
    if provider == "mock":
        return "mock"
    return "openai"

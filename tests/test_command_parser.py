from __future__ import annotations

from infenv.command_parser import command_help_lines, parse_command, slash_command_suggestions


def test_parse_generate_slash_command() -> None:
    command = parse_command("/generate make an obstructed maze", llm_provider="mock")

    assert command.action == "generate_environment"
    assert command.prompt == "make an obstructed maze"


def test_parse_unknown_slash_command_is_unsupported() -> None:
    command = parse_command("/quit", llm_provider="mock")

    assert command.action == "unsupported"
    assert command.reason is not None
    assert "Unknown command" in command.reason


def test_parse_list_command_returns_command_list() -> None:
    command = parse_command("/list", llm_provider="mock")

    assert command.action == "list_commands"


def test_parse_stop_command() -> None:
    command = parse_command("/stop", llm_provider="mock")

    assert command.action == "stop"


def test_parse_bare_minigrid_action_is_not_generation_prompt() -> None:
    command = parse_command("right", llm_provider="openai", llm=ExplodingLLM())

    assert command.action == "unsupported"
    assert command.reason is not None
    assert "MiniGrid action" in command.reason


def test_parse_run_current_environment_request() -> None:
    command = parse_command(
        "/run this environment using an LLM policy",
        llm_provider="mock",
    )

    assert command.action == "run_policy"
    assert command.policy == "llm"
    assert command.target == "current_environment"


def test_parse_config_request() -> None:
    command = parse_command(
        "/config provider=mock planner_model=planner navigator_model=navigator timeout_seconds=11 planner_timeout_seconds=22 navigator_timeout_seconds=33",
        llm_provider="mock",
    )

    assert command.action == "configure_llm"
    assert command.config is not None
    assert command.config.planner_model == "planner"
    assert command.config.navigator_model == "navigator"
    assert command.config.openai_timeout_seconds == 11.0
    assert command.config.planner_timeout_seconds == 22.0
    assert command.config.navigator_timeout_seconds == 33.0


def test_parse_uppercase_config_request() -> None:
    command = parse_command(
        "/config INFENV_LLM_PROVIDER=mock OPENAI_BASE_URL=https://example.test OPENAI_TIMEOUT_SECONDS=19",
        llm_provider="mock",
    )

    assert command.action == "configure_llm"
    assert command.config is not None
    assert command.config.llm_provider == "mock"
    assert command.config.base_url == "https://example.test"
    assert command.config.openai_timeout_seconds == 19.0


def test_parse_invalid_provider_config_is_unsupported() -> None:
    command = parse_command("/config INFENV_LLM_PROVIDER=crush", llm_provider="mock")

    assert command.action == "unsupported"
    assert command.reason is not None
    assert "Invalid provider value" in command.reason


def test_parse_run_random_policy() -> None:
    command = parse_command("/run random", llm_provider="mock")

    assert command.action == "run_policy"
    assert command.policy == "random"


def test_parse_run_keyboard_is_temporarily_disabled() -> None:
    command = parse_command("/run keyboard", llm_provider="mock")

    assert command.action == "unsupported"
    assert command.reason is not None
    assert "Keyboard policy is temporarily disabled" in command.reason


def test_command_help_and_suggestions_include_core_commands() -> None:
    lines = command_help_lines()
    suggestions = slash_command_suggestions()

    assert "/help" in lines
    assert "/run keyboard (disabled)" in lines
    assert (
        "/config timeout_seconds=20 planner_timeout_seconds=45 navigator_timeout_seconds=20"
        in lines
    )
    assert "/list envs" in suggestions
    assert "/stop" in suggestions
    assert "/run keyboard" not in suggestions


class ExplodingLLM:
    def complete_json_raw(self, *, system: str, prompt: str, schema: dict[str, object]) -> str:
        del system, prompt, schema
        raise AssertionError("bare actions should not call the command parser LLM")

    def complete_json(
        self, *, system: str, prompt: str, schema: dict[str, object]
    ) -> dict[str, object]:
        del system, prompt, schema
        raise AssertionError("bare actions should not call the command parser LLM")

    def complete_text(self, *, system: str, prompt: str) -> str:
        del system, prompt
        raise AssertionError("bare actions should not call the command parser LLM")

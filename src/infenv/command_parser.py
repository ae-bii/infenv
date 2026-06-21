"""Parse natural-language and slash commands into harness actions."""

from __future__ import annotations

from typing import Literal

from pydantic import ValidationError

from infenv.actions import VALID_ACTION_NAMES
from infenv.commands import HarnessCommand
from infenv.commands import LLMConfigUpdate
from infenv.llm import LLMClient
from infenv.llm import complete_structured_output
from infenv.llm import default_planner_model
from infenv.llm import make_llm_client

PolicyName = Literal[
    "llm",
    "mock",
    "random",
    "keyboard",
    "vision_stub",
    "pixel_stub",
    "controller_stub",
    "replay",
]
KNOWN_SLASH_COMMANDS = (
    "/generate",
    "/run",
    "/config",
    "/save-config",
    "/list",
    "/help",
    "/stop",
    "/exit",
)
KNOWN_CONFIG_KEYS = {
    "provider": "llm_provider",
    "infenv_llm_provider": "llm_provider",
    "api_key": "api_key",
    "openai_api_key": "api_key",
    "base_url": "base_url",
    "openai_base_url": "base_url",
    "planner_model": "planner_model",
    "infenv_planner_model": "planner_model",
    "navigator_model": "navigator_model",
    "infenv_navigator_model": "navigator_model",
    "timeout_seconds": "openai_timeout_seconds",
    "openai_timeout_seconds": "openai_timeout_seconds",
    "openai_timeout": "openai_timeout_seconds",
    "planner_timeout_seconds": "planner_timeout_seconds",
    "infenv_planner_timeout_seconds": "planner_timeout_seconds",
    "navigator_timeout_seconds": "navigator_timeout_seconds",
    "infenv_navigator_timeout_seconds": "navigator_timeout_seconds",
}

COMMAND_PARSER_SYSTEM_PROMPT = """
You are a JSON-only command parser for the InfEnv MiniGrid harness.

Convert one user input into exactly one HarnessCommand JSON object.

Rules:
- Return JSON only. No prose, markdown, code fences, or explanations.
- Use action="generate_environment" when the user wants to create/build/make an environment.
- Use action="run_policy" when the user wants to run a policy against the current environment.
- Use action="configure_llm" when the user wants to set API key, base URL, provider, or model names.
- Use action="unsupported" when the request is not a valid InfEnv harness command.
- Preserve the original text in raw_input.
- For /generate, place only the environment description in prompt, not the slash command itself.
- For /run this environment using an LLM policy, use target="current_environment" and policy="llm".
- Unknown slash commands are invalid and must produce action="unsupported".
""".strip()


def parse_command(
    text: str,
    *,
    llm_provider: str = "mock",
    model: str | None = None,
    llm: LLMClient | None = None,
) -> HarnessCommand:
    """Parse user input into a structured harness command."""

    if _looks_like_bare_policy_action(text):
        return _unsupported_bare_policy_action(text)

    if _looks_like_slash_command(text):
        return _heuristic_parse(text)

    if llm_provider == "mock":
        return _heuristic_parse(text)

    model_name = model or default_planner_model()
    parser_llm = llm or make_llm_client(llm_provider, model_name, role="planner")
    return complete_structured_output(
        parser_llm,
        component="command_parser",
        expected_type="HarnessCommand",
        system=COMMAND_PARSER_SYSTEM_PROMPT,
        prompt=f"user_input={text}",
        schema=HarnessCommand.model_json_schema(),
        validator=HarnessCommand.model_validate,
        local_repair=lambda failure: _heuristic_parse(text),
    )


def command_help_lines() -> list[str]:
    """Return the supported command descriptions for the TUI."""

    return [
        "/generate <prompt>",
        "/run llm",
        "/run mock",
        "/run random",
        "/run keyboard",
        "/run vision",
        "/run pixel_stub",
        "/run controller_stub",
        "/list",
        "/list envs",
        "/list templates",
        "/config KEY=value",
        "/config timeout_seconds=20 planner_timeout_seconds=45 navigator_timeout_seconds=20",
        "/save-config",
        "/help",
        "/stop",
        "/exit",
    ]


def slash_command_suggestions() -> list[str]:
    """Return slash command suggestions for the TUI dropdown."""

    return [line for line in command_help_lines() if "(disabled)" not in line]


def _heuristic_parse(text: str) -> HarnessCommand:
    stripped = text.strip()
    lowered = stripped.lower()

    if stripped == "":
        return HarnessCommand(action="unsupported", raw_input=text, reason="empty command")

    if lowered in {"exit", "quit"}:
        return HarnessCommand(action="exit", raw_input=text)
    if lowered == "/exit":
        return HarnessCommand(action="exit", raw_input=text)
    if lowered == "/stop":
        return HarnessCommand(action="stop", raw_input=text)
    if lowered in {"/help", "help"} or "what can i do" in lowered:
        return HarnessCommand(action="show_help", raw_input=text)

    if lowered == "/list":
        return HarnessCommand(action="list_commands", raw_input=text)
    if lowered in {"/list templates", "list templates", "show templates"}:
        return HarnessCommand(action="list_templates", raw_input=text)
    if lowered in {"/list envs", "/list environments", "list envs", "list environments"}:
        return HarnessCommand(action="list_envs", raw_input=text)
    if lowered in {"/save-config", "save config"}:
        return HarnessCommand(action="save_config", raw_input=text)

    if lowered.startswith("/generate"):
        prompt = stripped[len("/generate") :].strip()
        return _generate_or_unsupported(text, prompt)

    if lowered.startswith("/run"):
        return _parse_run_command(text)

    if lowered.startswith("/config"):
        return _parse_config_command(text)

    if _looks_like_slash_command(stripped):
        return HarnessCommand(
            action="unsupported",
            raw_input=text,
            reason=f"Unknown command: {stripped}. Type /help for commands.",
        )

    if _looks_like_config_request(lowered):
        return _parse_config_payload(stripped, raw_input=text)

    if _looks_like_run_request(lowered):
        return HarnessCommand(
            action="run_policy",
            raw_input=text,
            policy=_extract_policy(lowered),
            target="current_environment",
        )

    if _looks_like_bare_policy_action(stripped):
        return _unsupported_bare_policy_action(text)

    return HarnessCommand(
        action="generate_environment",
        raw_input=text,
        prompt=stripped,
    )


def _parse_run_command(text: str) -> HarnessCommand:
    stripped = text.strip()
    lowered = stripped.lower()
    remainder = stripped[len("/run") :].strip()
    if remainder == "":
        return HarnessCommand(
            action="run_policy",
            raw_input=text,
            policy="llm",
            target="current_environment",
        )
    if "this environment" in lowered or "current environment" in lowered:
        return HarnessCommand(
            action="run_policy",
            raw_input=text,
            policy=_extract_policy(lowered),
            target="current_environment",
        )
    first_token = remainder.split()[0].lower()
    if first_token == "llm":
        policy: PolicyName = "llm"
    elif first_token == "mock":
        policy = "mock"
    elif first_token == "random":
        policy = "random"
    elif first_token == "keyboard":
        policy = "keyboard"
    elif first_token == "replay":
        policy = "replay"
    elif first_token == "vision":
        policy = "vision_stub"
    elif first_token in {"pixel", "pixel_stub"}:
        policy = "pixel_stub"
    elif first_token in {"controller", "controller_stub"}:
        policy = "controller_stub"
    else:
        return HarnessCommand(
            action="unsupported",
            raw_input=text,
            reason=f"Unknown run target: {remainder}. Type /help for commands.",
        )
    return HarnessCommand(
        action="run_policy",
        raw_input=text,
        policy=policy,
        target="current_environment",
    )


def _parse_config_command(text: str) -> HarnessCommand:
    payload_text = text.strip()[len("/config") :].strip()
    if payload_text == "":
        return HarnessCommand(
            action="unsupported",
            raw_input=text,
            reason="config command is missing assignments",
        )
    return _parse_config_payload(payload_text, raw_input=text)


def _parse_config_payload(payload_text: str, *, raw_input: str) -> HarnessCommand:
    update, errors = _parse_config_update(payload_text)
    if errors:
        return HarnessCommand(
            action="unsupported",
            raw_input=raw_input,
            reason="; ".join(errors),
        )
    if (
        update.llm_provider is None
        and update.api_key is None
        and update.base_url is None
        and update.planner_model is None
        and update.navigator_model is None
        and update.openai_timeout_seconds is None
        and update.planner_timeout_seconds is None
        and update.navigator_timeout_seconds is None
    ):
        return HarnessCommand(
            action="unsupported",
            raw_input=raw_input,
            reason="No config changes detected.",
        )
    return HarnessCommand(
        action="configure_llm",
        raw_input=raw_input,
        config=update,
    )


def _generate_or_unsupported(raw_input: str, prompt: str) -> HarnessCommand:
    if prompt == "":
        return HarnessCommand(
            action="unsupported",
            raw_input=raw_input,
            reason="generate command is missing an environment description",
        )
    return HarnessCommand(action="generate_environment", raw_input=raw_input, prompt=prompt)


def _extract_policy(text: str) -> PolicyName:
    lowered = text.lower()
    if "random" in lowered:
        return "random"
    if "keyboard" in lowered:
        return "keyboard"
    if "vision" in lowered:
        return "vision_stub"
    if "pixel" in lowered:
        return "pixel_stub"
    if "controller" in lowered:
        return "controller_stub"
    if "mock" in lowered:
        return "mock"
    if "replay" in lowered:
        return "replay"
    return "llm"


def _looks_like_run_request(text: str) -> bool:
    return "run" in text and (
        "policy" in text
        or "this environment" in text
        or "current environment" in text
        or "keyboard" in text
        or "vision" in text
        or "pixel" in text
        or "controller" in text
        or "random" in text
        or "mock" in text
        or "replay" in text
    )


def _looks_like_config_request(text: str) -> bool:
    return any(
        token in text
        for token in (
            "api key",
            "base url",
            "planner model",
            "navigator model",
            "timeout seconds",
            "timeout_seconds",
            "use mock",
            "use openai",
            "provider",
            "openai_",
            "infenv_",
        )
    )


def _looks_like_slash_command(text: str) -> bool:
    return text.lstrip().startswith("/")


def _looks_like_bare_policy_action(text: str) -> bool:
    return text.strip().lower() in VALID_ACTION_NAMES


def _unsupported_bare_policy_action(text: str) -> HarnessCommand:
    action = text.strip().lower()
    return HarnessCommand(
        action="unsupported",
        raw_input=text,
        reason=(
            f"'{action}' is a MiniGrid action, not an environment command. "
            "Use /run llm, /run mock, /run random, /run keyboard, or /run vision instead."
        ),
    )


def _parse_config_update(text: str) -> tuple[LLMConfigUpdate, list[str]]:
    lowered = text.lower().strip()
    payload: dict[str, str] = {}
    unknown: dict[str, str] = {}
    errors: list[str] = []

    if lowered.startswith("use mock"):
        payload["llm_provider"] = "mock"
    elif lowered.startswith("use openai"):
        payload["llm_provider"] = "openai"

    tokens = [token for token in text.split() if "=" in token]
    for token in tokens:
        raw_key, raw_value = token.split("=", 1)
        normalized_key = raw_key.strip().lower()
        value = raw_value.strip()
        mapped_key = KNOWN_CONFIG_KEYS.get(normalized_key)
        if mapped_key is None:
            unknown[raw_key.strip()] = value
            continue
        if mapped_key == "llm_provider":
            provider_value = value.lower()
            if provider_value not in {"openai", "mock"}:
                errors.append(f"Invalid provider value: {value}. Expected one of: openai, mock.")
                continue
            payload["llm_provider"] = provider_value
            continue
        payload[mapped_key] = value

    natural_patterns = (
        ("api key", "api_key"),
        ("base url", "base_url"),
        ("planner model", "planner_model"),
        ("navigator model", "navigator_model"),
        ("timeout seconds", "openai_timeout_seconds"),
        ("planner timeout", "planner_timeout_seconds"),
        ("navigator timeout", "navigator_timeout_seconds"),
    )
    for phrase, key in natural_patterns:
        if phrase in lowered and key not in payload:
            tail = text.lower().split(phrase, 1)[1].strip()
            if tail != "":
                payload[key] = text.split(phrase, 1)[1].strip().split()[0]

    if unknown:
        unknown_keys = ", ".join(sorted(unknown))
        errors.append(f"Unknown config keys: {unknown_keys}.")

    try:
        update = LLMConfigUpdate.model_validate({**payload, "unknown": unknown})
    except ValidationError as exc:
        for error in exc.errors():
            field = ".".join(str(part) for part in error.get("loc", ()))
            message = str(error.get("msg", "invalid config"))
            if field:
                errors.append(f"{field}: {message}")
            else:
                errors.append(message)
        update = LLMConfigUpdate.model_validate({"unknown": unknown})
    return update, errors

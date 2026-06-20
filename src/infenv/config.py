"""Runtime and persisted LLM configuration helpers."""

from __future__ import annotations

import os
from pathlib import Path

from infenv.commands import LLMConfigUpdate
from infenv.llm import default_navigator_model
from infenv.llm import default_planner_model
from infenv.llm import openai_timeout_seconds_for_role

ENV_KEYS = (
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "INFENV_PLANNER_MODEL",
    "INFENV_NAVIGATOR_MODEL",
    "INFENV_LLM_PROVIDER",
    "OPENAI_TIMEOUT_SECONDS",
    "INFENV_PLANNER_TIMEOUT_SECONDS",
    "INFENV_NAVIGATOR_TIMEOUT_SECONDS",
)


def current_llm_config() -> dict[str, str]:
    """Return the current effective LLM configuration."""

    payload = {
        "OPENAI_BASE_URL": os.environ.get("OPENAI_BASE_URL", ""),
        "INFENV_PLANNER_MODEL": default_planner_model(),
        "INFENV_NAVIGATOR_MODEL": default_navigator_model(),
        "INFENV_LLM_PROVIDER": os.environ.get("INFENV_LLM_PROVIDER", "openai"),
        "OPENAI_TIMEOUT_SECONDS": _format_timeout_seconds(
            os.environ.get("OPENAI_TIMEOUT_SECONDS"),
            openai_timeout_seconds_for_role("default"),
        ),
        "INFENV_PLANNER_TIMEOUT_SECONDS": _format_timeout_seconds(
            os.environ.get("INFENV_PLANNER_TIMEOUT_SECONDS"),
            openai_timeout_seconds_for_role("planner"),
        ),
        "INFENV_NAVIGATOR_TIMEOUT_SECONDS": _format_timeout_seconds(
            os.environ.get("INFENV_NAVIGATOR_TIMEOUT_SECONDS"),
            openai_timeout_seconds_for_role("navigator"),
        ),
    }
    if os.environ.get("OPENAI_API_KEY"):
        payload["OPENAI_API_KEY"] = "***configured***"
    else:
        payload["OPENAI_API_KEY"] = ""
    return payload


def apply_llm_config(update: LLMConfigUpdate) -> dict[str, str]:
    """Apply config updates to the current process environment."""

    changed: dict[str, str] = {}
    if update.api_key is not None:
        os.environ["OPENAI_API_KEY"] = update.api_key
        changed["OPENAI_API_KEY"] = "***configured***"
    if update.base_url is not None:
        os.environ["OPENAI_BASE_URL"] = update.base_url
        changed["OPENAI_BASE_URL"] = update.base_url
    if update.planner_model is not None:
        os.environ["INFENV_PLANNER_MODEL"] = update.planner_model
        changed["INFENV_PLANNER_MODEL"] = update.planner_model
    if update.navigator_model is not None:
        os.environ["INFENV_NAVIGATOR_MODEL"] = update.navigator_model
        changed["INFENV_NAVIGATOR_MODEL"] = update.navigator_model
    if update.openai_timeout_seconds is not None:
        timeout = _stringify_timeout(update.openai_timeout_seconds)
        os.environ["OPENAI_TIMEOUT_SECONDS"] = timeout
        changed["OPENAI_TIMEOUT_SECONDS"] = timeout
    if update.planner_timeout_seconds is not None:
        timeout = _stringify_timeout(update.planner_timeout_seconds)
        os.environ["INFENV_PLANNER_TIMEOUT_SECONDS"] = timeout
        changed["INFENV_PLANNER_TIMEOUT_SECONDS"] = timeout
    if update.navigator_timeout_seconds is not None:
        timeout = _stringify_timeout(update.navigator_timeout_seconds)
        os.environ["INFENV_NAVIGATOR_TIMEOUT_SECONDS"] = timeout
        changed["INFENV_NAVIGATOR_TIMEOUT_SECONDS"] = timeout
    if update.llm_provider is not None:
        os.environ["INFENV_LLM_PROVIDER"] = update.llm_provider
        changed["INFENV_LLM_PROVIDER"] = update.llm_provider
    return changed


def save_current_config_to_dotenv(path: Path | None = None) -> Path:
    """Persist the current LLM config into the project .env file."""

    dotenv_path = path or (Path.cwd() / ".env")
    existing = _read_dotenv(dotenv_path)
    current = {
        "OPENAI_API_KEY": os.environ.get("OPENAI_API_KEY", ""),
        "OPENAI_BASE_URL": os.environ.get("OPENAI_BASE_URL", ""),
        "INFENV_PLANNER_MODEL": os.environ.get("INFENV_PLANNER_MODEL", default_planner_model()),
        "INFENV_NAVIGATOR_MODEL": os.environ.get(
            "INFENV_NAVIGATOR_MODEL", default_navigator_model()
        ),
        "INFENV_LLM_PROVIDER": os.environ.get("INFENV_LLM_PROVIDER", "openai"),
        "OPENAI_TIMEOUT_SECONDS": _format_timeout_seconds(
            os.environ.get("OPENAI_TIMEOUT_SECONDS"),
            openai_timeout_seconds_for_role("default"),
        ),
        "INFENV_PLANNER_TIMEOUT_SECONDS": _format_timeout_seconds(
            os.environ.get("INFENV_PLANNER_TIMEOUT_SECONDS"),
            openai_timeout_seconds_for_role("planner"),
        ),
        "INFENV_NAVIGATOR_TIMEOUT_SECONDS": _format_timeout_seconds(
            os.environ.get("INFENV_NAVIGATOR_TIMEOUT_SECONDS"),
            openai_timeout_seconds_for_role("navigator"),
        ),
    }
    existing.update(current)
    lines = [f"{key}={value}" for key, value in existing.items() if value != ""]
    dotenv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dotenv_path


def _read_dotenv(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    payload: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line.startswith("export "):
            line = line[7:].strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key in ENV_KEYS:
            payload[key] = value.strip().strip("'\"")
    return payload


def _format_timeout_seconds(raw_value: str | None, fallback: float) -> str:
    if raw_value is not None and raw_value.strip() != "":
        return raw_value.strip()
    return _stringify_timeout(fallback)


def _stringify_timeout(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return str(value)

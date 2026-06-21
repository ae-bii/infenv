"""Structured command models for the InfEnv harness."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic import field_validator


class LLMConfigUpdate(BaseModel):
    """Updates to runtime LLM configuration."""

    model_config = ConfigDict(extra="forbid")

    llm_provider: Literal["openai", "mock"] | None = None
    api_key: str | None = None
    base_url: str | None = None
    planner_model: str | None = None
    navigator_model: str | None = None
    openai_timeout_seconds: float | None = None
    planner_timeout_seconds: float | None = None
    navigator_timeout_seconds: float | None = None
    unknown: dict[str, str] = Field(default_factory=dict)

    @field_validator(
        "openai_timeout_seconds",
        "planner_timeout_seconds",
        "navigator_timeout_seconds",
        mode="before",
    )
    @classmethod
    def _normalize_timeout_seconds(cls, value: object) -> float | None:
        if value is None:
            return None
        if isinstance(value, str):
            stripped = value.strip()
            if stripped == "":
                raise ValueError("timeout seconds must be a positive number")
            value = stripped
        try:
            timeout = float(str(value))
        except (TypeError, ValueError) as exc:
            raise ValueError("timeout seconds must be a positive number") from exc
        if timeout <= 0:
            raise ValueError("timeout seconds must be a positive number")
        return timeout


class HarnessCommand(BaseModel):
    """A user intent parsed from natural language or slash commands."""

    model_config = ConfigDict(extra="forbid")

    action: Literal[
        "generate_environment",
        "run_policy",
        "configure_llm",
        "show_help",
        "list_templates",
        "list_envs",
        "list_commands",
        "save_config",
        "stop",
        "quit",
        "unsupported",
    ]
    raw_input: str
    prompt: str | None = None
    policy: (
        Literal[
            "llm",
            "mock",
            "random",
            "keyboard",
            "vision_stub",
            "pixel_stub",
            "controller_stub",
            "replay",
        ]
        | None
    ) = None
    target: Literal["current_environment"] | None = None
    config: LLMConfigUpdate | None = None
    reason: str | None = None

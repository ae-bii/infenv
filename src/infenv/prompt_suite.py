"""Shared prompt-suite models and loaders."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel
from pydantic import ConfigDict


class PromptCase(BaseModel):
    """One named prompt entry from a prompt suite."""

    model_config = ConfigDict(extra="forbid")

    name: str
    prompt: str


def load_prompt_cases(prompts_path: Path) -> list[PromptCase]:
    """Load a YAML list of prompt cases."""

    payload = yaml.safe_load(prompts_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"expected a list of prompts in {prompts_path}")
    return [PromptCase.model_validate(item) for item in payload]


def prompt_suite_path(name: str) -> Path:
    """Resolve a built-in prompt suite by name."""

    normalized = name.strip().lower()
    suites = {
        "challenge": Path("prompts/challenge_prompts.yaml"),
        "planner-smoke": Path("prompts/challenge_prompts.yaml"),
        "broad-natural": Path("prompts/broad_natural_prompts.yaml"),
    }
    if normalized not in suites:
        raise ValueError(f"unknown prompt suite: {name}")
    return suites[normalized]

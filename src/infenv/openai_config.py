"""Helpers for OpenAI-compatible client configuration."""

from __future__ import annotations

import os

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"


def get_openai_base_url() -> str | None:
    """Return the configured OpenAI-compatible base URL, if any."""
    base_url = os.environ.get("OPENAI_BASE_URL")
    if base_url is None:
        return None

    normalized = base_url.strip().rstrip("/")
    return normalized or None


def get_openai_client_kwargs() -> dict[str, str]:
    """Return keyword arguments for an OpenAI client constructor."""
    base_url = get_openai_base_url()
    if base_url is None:
        return {}
    return {"base_url": base_url}


def get_openai_responses_url() -> str:
    """Return the Responses API URL for the configured provider."""
    base_url = get_openai_base_url()
    if base_url is None:
        return f"{DEFAULT_OPENAI_BASE_URL}/responses"
    if base_url.endswith("/responses"):
        return base_url
    return f"{base_url}/responses"

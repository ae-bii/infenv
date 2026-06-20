"""Policy construction helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from infenv.llm import make_llm_client
from infenv.policies.keyboard_policy import KeyboardPolicy
from infenv.policies.llm_navigator import LLMNavigatorPolicy
from infenv.policies.mock_navigator import MockNavigatorPolicy
from infenv.policies.random_policy import RandomPolicy
from infenv.policies.replay_policy import ReplayPolicy
from infenv.policies.vision_stub import VisionStubPolicy


def make_policy(
    policy: str,
    *,
    env,
    llm_provider: Literal["openai", "mock"],
    model: str,
    trace_path: Path | None = None,
):
    """Construct one of the supported navigation policies."""

    if policy == "random":
        return RandomPolicy(env.action_space)
    if policy == "mock":
        return MockNavigatorPolicy()
    if policy == "llm":
        if llm_provider == "mock":
            return MockNavigatorPolicy()
        return LLMNavigatorPolicy(make_llm_client(llm_provider, model))
    if policy == "vision_stub":
        return VisionStubPolicy()
    if policy == "keyboard":
        return KeyboardPolicy()
    if policy == "replay":
        if trace_path is None:
            raise ValueError("replay policy requires trace_path")
        return ReplayPolicy(trace_path)
    raise ValueError(f"unknown policy: {policy}")

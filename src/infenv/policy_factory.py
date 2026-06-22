"""Policy construction helpers."""

from __future__ import annotations

import importlib
from pathlib import Path
from threading import Event
from typing import Literal

from infenv.llm import make_llm_client
from infenv.policies.llm_navigator import LLMNavigatorPolicy
from infenv.policies.mock_navigator import MockNavigatorPolicy
from infenv.policies.pixel_policy import PixelStubPolicy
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
    cancel_event: Event | None = None,
):
    """Construct one of the supported navigation policies."""

    if policy == "random":
        return RandomPolicy(env.action_space)
    if policy == "mock":
        return MockNavigatorPolicy()
    if policy == "llm":
        if llm_provider == "mock":
            return MockNavigatorPolicy()
        return LLMNavigatorPolicy(make_llm_client(llm_provider, model, role="navigator"))
    if policy == "keyboard":
        keyboard_policy_cls = importlib.import_module(
            "infenv.policies.keyboard_policy"
        ).PygameKeyboardPolicy
        return keyboard_policy_cls(env, cancel_event=cancel_event)
    if policy == "vision_stub":
        return VisionStubPolicy()
    if policy in {"pixel_stub", "controller_stub"}:
        return PixelStubPolicy()
    if policy == "replay":
        if trace_path is None:
            raise ValueError("replay policy requires trace_path")
        return ReplayPolicy(trace_path)
    raise ValueError(f"unknown policy: {policy}")

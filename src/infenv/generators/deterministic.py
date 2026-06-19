"""Deterministic prompt-to-scene generator."""

from __future__ import annotations

from infenv.generator import generate_scene
from infenv.parser import parse_prompt_deterministic
from infenv.schema import SceneSpec


class DeterministicSceneGenerator:
    """Generate scenes by parsing prompts deterministically and compiling them."""

    def __init__(self, seed: int = 0):
        self.seed = seed

    def __call__(self, prompt: str, repair_context: str | None = None) -> SceneSpec:
        del repair_context
        request = parse_prompt_deterministic(prompt, seed=self.seed)
        return generate_scene(request)

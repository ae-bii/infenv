"""Optional LLM-backed scene generator."""

from __future__ import annotations

import os
from contextlib import contextmanager

from infenv.generator import generate_scene
from infenv.generators.deterministic import DeterministicSceneGenerator
from infenv.parser import parse_prompt_with_llm
from infenv.schema import SceneSpec


class LLMSceneGenerator:
    """Generate scenes with an optional LLM-backed parsing step."""

    def __init__(
        self,
        provider: str = "mock",
        model: str = "gpt-5.5",
        seed: int = 0,
    ):
        self.provider = provider
        self.model = model
        self.seed = seed
        self._fallback = DeterministicSceneGenerator(seed=seed)

    def __call__(self, prompt: str, repair_context: str | None = None) -> SceneSpec:
        if self.provider == "mock":
            return self._fallback(prompt, repair_context=repair_context)

        composed_prompt = prompt if repair_context is None else f"{prompt}\n\n{repair_context}"
        with self._llm_env():
            request = parse_prompt_with_llm(composed_prompt, seed=self.seed)
        return generate_scene(request)

    @contextmanager
    def _llm_env(self):
        previous_use_llm = os.environ.get("INFENV_USE_LLM")
        previous_model = os.environ.get("INFENV_LLM_MODEL")
        os.environ["INFENV_USE_LLM"] = "1"
        os.environ["INFENV_LLM_MODEL"] = self.model
        try:
            yield
        finally:
            if previous_use_llm is None:
                os.environ.pop("INFENV_USE_LLM", None)
            else:
                os.environ["INFENV_USE_LLM"] = previous_use_llm

            if previous_model is None:
                os.environ.pop("INFENV_LLM_MODEL", None)
            else:
                os.environ["INFENV_LLM_MODEL"] = previous_model

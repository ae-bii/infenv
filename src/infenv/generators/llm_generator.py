"""Optional LLM-backed scene generators."""

from __future__ import annotations

import os
from contextlib import contextmanager

from infenv.generator import generate_scene
from infenv.generators.deterministic import DeterministicSceneGenerator
from infenv.openai_config import get_openai_base_url
from infenv.parser import parse_prompt_with_llm
from infenv.schema import SceneSpec

SUPPORTED_PROVIDERS = {"mock", "openai"}
LLM_SPEC_SYSTEM_PROMPT = """You are generating a valid 2D environment SceneSpec JSON.
Return only valid JSON.

Requirements:
- Match the SceneSpec shape exactly.
- Use supported entities and goal types only.
- Keep the agent on a valid floor tile.
- Keep required keys reachable before locked doors.
- Place objects on valid positions.
- Do not add commentary or markdown."""


def _validate_provider(provider: str) -> str:
    normalized = provider.strip().lower()
    if normalized not in SUPPORTED_PROVIDERS:
        msg = f"unsupported LLM provider: {provider}"
        raise ValueError(msg)
    return normalized


class LLMSceneGenerator:
    """Generate scenes by first parsing a prompt with an LLM-backed request parser."""

    def __init__(
        self,
        provider: str = "mock",
        model: str = "gpt-5.5",
        seed: int = 0,
    ):
        self.provider = _validate_provider(provider)
        self.model = model
        self.seed = seed
        self._fallback = DeterministicSceneGenerator(seed=seed)

    def __call__(self, prompt: str, repair_context: str | None = None) -> SceneSpec:
        if self.provider == "mock":
            return self._fallback(prompt, repair_context=repair_context)

        if not os.environ.get("OPENAI_API_KEY"):
            msg = "openai provider requires OPENAI_API_KEY"
            raise RuntimeError(msg)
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


class LLMSpecSceneGenerator:
    """Generate full SceneSpec JSON directly from an LLM."""

    def __init__(
        self,
        provider: str = "mock",
        model: str = "gpt-5.5",
        seed: int = 0,
    ):
        self.provider = _validate_provider(provider)
        self.model = model
        self.seed = seed
        self._fallback = DeterministicSceneGenerator(seed=seed)

    def __call__(self, prompt: str, repair_context: str | None = None) -> SceneSpec:
        if self.provider == "mock":
            return self._fallback(prompt, repair_context=repair_context)

        response_text = self._query_llm(self._compose_prompt(prompt, repair_context))
        return SceneSpec.model_validate_json(response_text)

    def _compose_prompt(self, prompt: str, repair_context: str | None) -> str:
        parts = [
            f"Seed: {self.seed}",
            "",
            "User prompt:",
            prompt,
        ]
        if repair_context is not None:
            parts.extend(["", "Repair context:", repair_context])
        return "\n".join(parts)

    def _query_llm(self, prompt: str) -> str:
        if not os.environ.get("OPENAI_API_KEY"):
            msg = "openai provider requires OPENAI_API_KEY"
            raise RuntimeError(msg)
        try:
            openai_module = __import__("openai")
        except ModuleNotFoundError as exc:  # pragma: no cover - runtime dependency path
            msg = "openai provider requires the openai package"
            raise RuntimeError(msg) from exc

        base_url = get_openai_base_url()
        if base_url is None:
            client = openai_module.OpenAI()
        else:
            client = openai_module.OpenAI(base_url=base_url)
        response = client.responses.create(
            model=self.model,
            input=[
                {
                    "role": "system",
                    "content": LLM_SPEC_SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
        )
        text = getattr(response, "output_text", None)
        if text:
            return str(text)

        output = getattr(response, "output", [])
        if output:
            content = output[0].content[0].text
            return str(content)

        msg = "openai responses API did not return text content"
        raise ValueError(msg)

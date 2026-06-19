"""Optional LLM-backed scene generators."""

from __future__ import annotations

import copy
import json
import os
import re
from contextlib import contextmanager
from typing import Any

from infenv.generator import generate_scene
from infenv.generators.deterministic import DeterministicSceneGenerator
from infenv.registry.colors import DEFAULT_COLORS
from infenv.openai_config import get_openai_base_url
from infenv.openai_config import get_openai_timeout_seconds
from infenv.registry.objects import OBJECT_DEFS
from infenv.parser import parse_prompt_with_llm
from infenv.schema import SceneSpec

SUPPORTED_PROVIDERS = {"mock", "openai"}
LLM_SPEC_SYSTEM_PROMPT = """You are generating a valid 2D environment SceneSpec JSON.
Return only valid JSON.

Requirements:
- Match the SceneSpec shape exactly.
- Use registry-backed object types and supported goal types only.
- Use open color strings; preferred palette: red, blue, green, yellow, purple, grey, orange, brown, pink, white, black.
- Keep the agent on a valid floor tile.
- Keep required keys reachable before locked doors.
- Place objects on valid positions.
- Use exact object and door ids in goal.target and goal.required_item.
- Do not use bare type names like key or goal when an id is available.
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
        payload = json.loads(response_text)
        normalized_payload = _normalize_scene_spec_payload(payload)
        return SceneSpec.model_validate(normalized_payload)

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
        client = (
            openai_module.OpenAI() if base_url is None else openai_module.OpenAI(base_url=base_url)
        )
        response = client.responses.create(
            model=self.model,
            instructions=LLM_SPEC_SYSTEM_PROMPT,
            input=prompt,
            timeout=get_openai_timeout_seconds(),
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


def _normalize_scene_spec_payload(payload: Any) -> Any:
    if not isinstance(payload, dict):
        return payload

    normalized = copy.deepcopy(payload)
    goal = normalized.get("goal")
    objects = normalized.get("objects", [])
    doors = normalized.get("doors", [])

    if not isinstance(goal, dict):
        return normalized

    target = goal.get("target")
    if isinstance(target, str):
        resolved_target = _resolve_goal_target(
            target,
            str(goal.get("type") or "").strip().lower(),
            objects,
            doors,
        )
        if resolved_target is not None:
            goal["target"] = resolved_target

    required_item = goal.get("required_item")
    if isinstance(required_item, str):
        resolved_required_item = _resolve_object_reference(required_item, objects)
        if resolved_required_item is not None:
            goal["required_item"] = resolved_required_item

    return normalized


def _resolve_goal_target(
    target: str,
    goal_type: str,
    objects: list[dict[str, Any]],
    doors: list[dict[str, Any]],
) -> str | None:
    normalized_target = _normalize_reference_text(target)
    if _reference_is_known(target, objects, doors):
        return target

    color = _extract_color(normalized_target)
    if goal_type in {"reach_goal", "place_object"}:
        return _first_object_id(objects, "goal", color=color)

    if goal_type == "unlock_door":
        return _first_door_id(doors, color=color)

    resolved_object = _resolve_object_reference(target, objects)
    if resolved_object is not None:
        return resolved_object

    if color is not None:
        return _first_object_id_by_color(objects, color)

    if "door" in normalized_target:
        return _first_door_id(doors)

    return None


def _resolve_object_reference(target: str, objects: list[dict[str, Any]]) -> str | None:
    if _reference_is_known(target, objects, []):
        return target

    normalized_target = _normalize_reference_text(target)
    color = _extract_color(normalized_target)
    object_type = _infer_object_type(normalized_target)
    if object_type is not None:
        resolved = _first_object_id(objects, object_type, color=color)
        if resolved is not None:
            return resolved

    if color is not None:
        return _first_object_id_by_color(objects, color)

    return None


def _reference_is_known(
    reference: str,
    objects: list[dict[str, Any]],
    doors: list[dict[str, Any]],
) -> bool:
    known_ids = {
        candidate["id"]
        for candidate in objects
        if isinstance(candidate, dict) and isinstance(candidate.get("id"), str)
    }
    known_ids.update(
        candidate["id"]
        for candidate in doors
        if isinstance(candidate, dict) and isinstance(candidate.get("id"), str)
    )
    return reference in known_ids


def _first_object_id(
    objects: list[dict[str, Any]],
    object_type: str,
    *,
    color: str | None = None,
) -> str | None:
    for candidate in objects:
        if not isinstance(candidate, dict):
            continue
        if str(candidate.get("type")) != object_type:
            continue
        if color is not None and str(candidate.get("color")) != color:
            continue
        candidate_id = candidate.get("id")
        if isinstance(candidate_id, str):
            return candidate_id
    return None


def _first_object_id_by_color(objects: list[dict[str, Any]], color: str) -> str | None:
    for candidate in objects:
        if not isinstance(candidate, dict):
            continue
        if str(candidate.get("color")) != color:
            continue
        candidate_id = candidate.get("id")
        if isinstance(candidate_id, str):
            return candidate_id
    return None


def _first_door_id(
    doors: list[dict[str, Any]],
    *,
    color: str | None = None,
) -> str | None:
    for candidate in doors:
        if not isinstance(candidate, dict):
            continue
        if color is not None and str(candidate.get("color")) != color:
            continue
        candidate_id = candidate.get("id")
        if isinstance(candidate_id, str):
            return candidate_id
    return None


def _infer_object_type(reference: str) -> str | None:
    normalized_reference = _normalize_reference_text(reference)
    for object_type in tuple(str(key) for key in OBJECT_DEFS.keys()):
        normalized_object_type: str = object_type.replace("_", " ")
        if re.search(rf"\b{re.escape(normalized_object_type)}\b", normalized_reference):
            return object_type
    if re.search(r"\bcup\b", reference):
        return "can"
    return None


def _extract_color(reference: str) -> str | None:
    for color in DEFAULT_COLORS:
        if re.search(rf"\b{color}\b", reference):
            return color
    return None


def _normalize_reference_text(reference: str) -> str:
    return re.sub(r"\s+", " ", reference.replace("_", " ").replace("-", " ").strip().lower())

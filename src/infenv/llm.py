"""LLM client abstraction used by the planner and navigator."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Protocol

_DOTENV_LOADED = False


class LLMClient(Protocol):
    """Protocol for a JSON- and text-capable LLM client."""

    def complete_json(
        self,
        *,
        system: str,
        prompt: str,
        schema: dict[str, Any],
    ) -> dict[str, Any]:
        ...

    def complete_text(self, *, system: str, prompt: str) -> str:
        ...


def _load_dotenv_once() -> None:
    global _DOTENV_LOADED
    if _DOTENV_LOADED:
        return

    search_paths = (
        Path.cwd() / ".env",
        Path(__file__).resolve().parents[2] / ".env",
    )
    seen: set[Path] = set()
    for path in search_paths:
        if path in seen or not path.exists():
            continue
        seen.add(path)
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip("'\"")
            if key and key not in os.environ:
                os.environ[key] = value

    _DOTENV_LOADED = True


class OpenAIClient:
    """OpenAI Responses API client."""

    def __init__(self, model: str):
        self.model = model

    def _client(self):
        _load_dotenv_once()
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "LLM provider is set to openai but OPENAI_API_KEY is missing. "
                "Set OPENAI_API_KEY or run with --llm-provider mock for offline smoke tests."
            )

        try:
            from openai import OpenAI
        except ModuleNotFoundError as exc:
            raise RuntimeError("openai package is missing. Run: uv sync --extra llm") from exc

        base_url = os.environ.get("OPENAI_BASE_URL") or None
        return OpenAI(api_key=api_key, base_url=base_url)

    def complete_json(
        self,
        *,
        system: str,
        prompt: str,
        schema: dict[str, Any],
    ) -> dict[str, Any]:
        client = self._client()
        response = client.responses.create(
            model=self.model,
            instructions=system,
            input=prompt,
            text={
                "format": {
                    "type": "json_schema",
                    "name": "response",
                    "strict": True,
                    "schema": schema,
                }
            },
        )
        payload = response.output_text
        if not payload:
            raise RuntimeError("OpenAI returned an empty JSON payload")
        try:
            return json.loads(payload)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"OpenAI returned invalid JSON: {payload}") from exc

    def complete_text(self, *, system: str, prompt: str) -> str:
        client = self._client()
        response = client.responses.create(
            model=self.model,
            instructions=system,
            input=prompt,
        )
        payload = response.output_text
        if not payload:
            raise RuntimeError("OpenAI returned an empty text payload")
        return payload


class MockLLMClient:
    """Deterministic offline client for tests and smoke runs."""

    def complete_json(
        self,
        *,
        system: str,
        prompt: str,
        schema: dict[str, Any],
    ) -> dict[str, Any]:
        del system
        lower_prompt = prompt.lower()
        schema_text = json.dumps(schema).lower()

        if "action" in schema_text and "reason" in schema_text:
            return {
                "action": "forward",
                "reason": "mock navigator advances forward",
            }

        command = _extract_command(prompt)
        template, size, env_id, difficulty = _infer_task_shape(command)

        return {
            "prompt": command,
            "mission": command,
            "backend": "minigrid",
            "template": template,
            "env_id": env_id,
            "seed": _extract_seed(prompt),
            "difficulty": difficulty,
            "size": size,
            "width": None,
            "height": None,
            "num_rooms": None,
            "num_objects": None,
            "num_distractors": 0,
            "num_obstacles": 0,
            "colors": _extract_colors(lower_prompt),
            "object_types": _extract_object_types(lower_prompt),
            "goal": {"kind": "freeform", "text": command},
            "requires_navigation": True,
            "use_custom_layout": False,
            "custom_layout_hint": None,
        }

    def complete_text(self, *, system: str, prompt: str) -> str:
        del system, prompt
        return "mock response"


def make_llm_client(provider: str, model: str) -> LLMClient:
    if provider == "mock":
        return MockLLMClient()
    if provider == "openai":
        return OpenAIClient(model=model)
    raise ValueError(f"unknown llm provider: {provider}")


def default_llm_model() -> str:
    """Return the shared model default from the environment."""

    _load_dotenv_once()
    return os.environ.get("INFENV_LLM_MODEL") or "gpt-5.5"


def default_planner_model() -> str:
    """Return the planner model default from the environment."""

    _load_dotenv_once()
    return os.environ.get("INFENV_PLANNER_MODEL") or default_llm_model()


def default_navigator_model() -> str:
    """Return the navigator model default from the environment."""

    _load_dotenv_once()
    return os.environ.get("INFENV_NAVIGATOR_MODEL") or default_llm_model()


def _extract_command(prompt: str) -> str:
    for prefix in ("command=", "prompt=", "mission="):
        if prefix in prompt:
            return prompt.split(prefix, 1)[1].strip()
    return prompt.strip()


def _extract_seed(prompt: str) -> int:
    for line in prompt.splitlines():
        stripped = line.strip()
        if stripped.startswith("seed="):
            try:
                return int(stripped.split("=", 1)[1])
            except ValueError:
                return 0
    return 0


def _extract_colors(text: str) -> list[str]:
    colors = [
        "red",
        "blue",
        "green",
        "yellow",
        "purple",
        "grey",
        "orange",
        "brown",
        "pink",
        "white",
        "black",
    ]
    return [color for color in colors if color in text]


def _extract_object_types(text: str) -> list[str]:
    object_types = [
        "key",
        "ball",
        "box",
        "goal",
        "lava",
        "water",
        "bridge",
        "table",
        "can",
        "moving_obstacle",
        "distractor",
    ]
    return [obj for obj in object_types if obj in text]


def _infer_task_shape(command: str) -> tuple[str, int | None, str | None, int]:
    text = command.lower()
    env_id = _extract_env_id(text)
    if env_id is not None:
        template = _template_from_env_id(env_id)
        return template, _size_for_template(template), env_id, _difficulty_from_text(text)

    if (
        "door key" in text
        or "locked door" in text
        or "locked-room" in text
        or ("locked room" in text and "key" in text and "door" in text)
        or ("red key" in text and "door" in text and "goal behind the door" in text)
    ):
        template = "door_key"
    elif "unlock pickup" in text or ("unlock" in text and "pickup" in text):
        template = "unlock_pickup"
    elif "blocked unlock pickup" in text:
        template = "blocked_unlock_pickup"
    elif "unlock" in text:
        template = "unlock"
    elif "key corridor" in text:
        template = "key_corridor"
    elif "locked room" in text:
        template = "locked_room"
    elif "four rooms" in text or "four-room" in text or "fourrooms" in text:
        template = "four_rooms"
    elif "multi room" in text or "many rooms" in text:
        template = "multi_room"
    elif "goto object" in text or "go to object" in text:
        template = "goto_object"
    elif "goto door" in text or "go to door" in text:
        template = "goto_door"
    elif "put near" in text:
        template = "put_near"
    elif "red blue door" in text or "red-blue-door" in text:
        template = "red_blue_door"
    elif "lava gap" in text:
        template = "lava_gap"
    elif "crossing" in text or "lava crossing" in text:
        template = "crossing"
    elif "dynamic obstacle" in text or "moving obstacle" in text or "moving obstacles" in text:
        template = "dynamic_obstacles"
    elif "memory" in text:
        template = "memory"
    elif "playground" in text:
        template = "playground"
    elif "fetch" in text or "pick up" in text or "pickup" in text:
        template = "fetch"
    else:
        template = "empty"

    return template, _size_for_template(template), None, _difficulty_from_text(text)


def _extract_env_id(text: str) -> str | None:
    marker = "minigrid-"
    if marker not in text:
        return None
    start = text.index(marker)
    candidate = text[start:]
    token = candidate.split()[0].strip(",.;:")
    if token.endswith(")") or token.endswith("]"):
        token = token[:-1]
    return token if token.endswith("-v0") else None


def _template_from_env_id(env_id: str) -> str:
    normalized = env_id.lower()
    if "doorkey" in normalized:
        return "door_key"
    if "unlockpickup" in normalized:
        return "unlock_pickup"
    if "blockedunlockpickup" in normalized:
        return "blocked_unlock_pickup"
    if "keycorridor" in normalized:
        return "key_corridor"
    if "lockedroom" in normalized:
        return "locked_room"
    if "fourrooms" in normalized:
        return "four_rooms"
    if "multiroom" in normalized:
        return "multi_room"
    if "gotoobject" in normalized:
        return "goto_object"
    if "gotodoor" in normalized:
        return "goto_door"
    if "fetch" in normalized:
        return "fetch"
    if "putnear" in normalized:
        return "put_near"
    if "redbluedoors" in normalized:
        return "red_blue_door"
    if "lavagap" in normalized:
        return "lava_gap"
    if "lavatraversing" in normalized or "crossing" in normalized:
        return "crossing"
    if "dynamic-obstacles" in normalized:
        return "dynamic_obstacles"
    if "memory" in normalized:
        return "memory"
    if "playground" in normalized:
        return "playground"
    return "empty"


def _size_for_template(template: str) -> int | None:
    return {
        "empty": 8,
        "door_key": 8,
        "unlock": 8,
        "unlock_pickup": 8,
        "blocked_unlock_pickup": 8,
        "key_corridor": 3,
        "locked_room": 8,
        "four_rooms": None,
        "multi_room": None,
        "goto_object": 6,
        "goto_door": 8,
        "fetch": 8,
        "put_near": 8,
        "red_blue_door": 8,
        "lava_gap": 6,
        "crossing": 9,
        "dynamic_obstacles": 8,
        "memory": 7,
        "playground": None,
    }.get(template)


def _difficulty_from_text(text: str) -> int:
    if any(word in text for word in ("difficult", "hard", "challenging", "advanced")):
        return 3
    if any(word in text for word in ("medium", "moderate")):
        return 2
    return 1

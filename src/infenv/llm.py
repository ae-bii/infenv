"""LLM client abstraction used by the planner and navigator."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from typing import Callable
from typing import Protocol
from typing import TypeVar

from infenv.artifacts import write_json
from infenv.artifacts import write_text

_DOTENV_LOADED = False
_STRUCTURED_OUTPUT_ATTEMPTS = 2
_DEFAULT_OPENAI_TIMEOUT_SECONDS = 30.0
_DEFAULT_PLANNER_TIMEOUT_SECONDS = 45.0
_DEFAULT_NAVIGATOR_TIMEOUT_SECONDS = 20.0
_DEFAULT_PLANNER_MAX_ATTEMPTS = 2
_DEFAULT_NAVIGATOR_MAX_ATTEMPTS = 2
T = TypeVar("T")


class LLMClient(Protocol):
    """Protocol for a JSON- and text-capable LLM client."""

    def complete_json_raw(
        self,
        *,
        system: str,
        prompt: str,
        schema: dict[str, Any],
    ) -> str: ...

    def complete_json(
        self,
        *,
        system: str,
        prompt: str,
        schema: dict[str, Any],
    ) -> dict[str, Any]: ...

    def complete_text(self, *, system: str, prompt: str) -> str: ...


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


@dataclass(slots=True)
class StructuredOutputAttempt:
    """One attempt to coerce a structured LLM response."""

    attempt: int
    mode: str
    error: str
    raw_response: str | None = None
    payload: Any | None = None
    prompt_tier: str | None = None
    prompt_chars: int | None = None
    prompt_tokens: int | None = None


class StructuredOutputError(RuntimeError):
    """Raised when a structured output never validates."""

    def __init__(
        self,
        *,
        component: str,
        expected_type: str,
        model: str,
        client_label: str,
        attempts: list[StructuredOutputAttempt],
    ):
        self.component = component
        self.expected_type = expected_type
        self.model = model
        self.client_label = client_label
        self.attempts = attempts
        super().__init__(self._build_message())

    def _build_message(self) -> str:
        latest_error = self.attempts[-1].error if self.attempts else "unknown error"
        return (
            f"{self.component} failed to produce valid {self.expected_type} JSON "
            f"with model={self.model} via {self.client_label} after "
            f"{len(self.attempts)} attempts. Last error: {latest_error}"
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation for artifacts."""

        return {
            "component": self.component,
            "expected_type": self.expected_type,
            "model": self.model,
            "client_label": self.client_label,
            "attempts": [asdict(attempt) for attempt in self.attempts],
            "message": str(self),
        }

    def raw_response_text(self) -> str:
        """Return the raw model payloads across all attempts."""

        if not self.attempts:
            return ""

        chunks: list[str] = []
        for attempt in self.attempts:
            meta_bits = [attempt.mode]
            if attempt.prompt_tier is not None:
                meta_bits.append(f"tier={attempt.prompt_tier}")
            if attempt.prompt_chars is not None:
                meta_bits.append(f"chars={attempt.prompt_chars}")
            if attempt.prompt_tokens is not None:
                meta_bits.append(f"tokens~{attempt.prompt_tokens}")
            chunks.append(f"# attempt {attempt.attempt} ({', '.join(meta_bits)})")
            chunks.append(attempt.raw_response or "<no raw response>")
            chunks.append("")
        return "\n".join(chunks).rstrip() + "\n"


class OpenAIClient:
    """OpenAI Responses API client."""

    def __init__(self, model: str, *, timeout_seconds: float | None = None):
        self.model = model
        self.timeout_seconds = timeout_seconds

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
        timeout_seconds = self.timeout_seconds or _openai_timeout_seconds()
        return OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout_seconds,
            max_retries=0,
        )

    def complete_json_raw(
        self,
        *,
        system: str,
        prompt: str,
        schema: dict[str, Any],
    ) -> str:
        client = self._client()
        timeout_seconds = self.timeout_seconds or _openai_timeout_seconds()
        response = client.responses.create(
            model=self.model,
            instructions=system,
            input=prompt,
            timeout=timeout_seconds,
            text={
                "format": {
                    "type": "json_schema",
                    "name": "response",
                    "strict": True,
                    "schema": schema,
                }
            },
        )
        payload = _extract_openai_response_text(response)
        if not payload:
            raise RuntimeError(
                "OpenAI returned an empty JSON payload; "
                f"response shape: {_response_shape_summary(response)}"
            )
        return payload

    def complete_json(
        self,
        *,
        system: str,
        prompt: str,
        schema: dict[str, Any],
    ) -> dict[str, Any]:
        payload = self.complete_json_raw(system=system, prompt=prompt, schema=schema)
        try:
            return _parse_json_response(payload)
        except Exception as exc:
            raise RuntimeError(f"OpenAI returned invalid JSON: {payload}") from exc

    def complete_text(self, *, system: str, prompt: str) -> str:
        client = self._client()
        timeout_seconds = self.timeout_seconds or _openai_timeout_seconds()
        response = client.responses.create(
            model=self.model,
            instructions=system,
            input=prompt,
            timeout=timeout_seconds,
        )
        payload = _extract_openai_response_text(response)
        if not payload:
            raise RuntimeError(
                "OpenAI returned an empty text payload; "
                f"response shape: {_response_shape_summary(response)}"
            )
        return payload


class MockLLMClient:
    """Deterministic offline client for tests and smoke runs."""

    def complete_json_raw(
        self,
        *,
        system: str,
        prompt: str,
        schema: dict[str, Any],
    ) -> str:
        payload = self.complete_json(system=system, prompt=prompt, schema=schema)
        return json.dumps(payload, indent=2, sort_keys=True)

    def complete_json(
        self,
        *,
        system: str,
        prompt: str,
        schema: dict[str, Any],
    ) -> dict[str, Any]:
        del system
        schema_text = json.dumps(schema).lower()

        if "action" in schema_text and "reason" in schema_text:
            return {
                "action": "forward",
                "reason": "mock navigator advances forward",
            }

        command = _extract_command(prompt)
        lower_command = command.lower()
        template, size, env_id, difficulty = _infer_task_shape(command)
        use_custom_layout = template == "custom"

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
            "colors": _extract_colors(lower_command),
            "object_types": _extract_object_types(lower_command),
            "features": _infer_scene_features(command),
            "goal": {"kind": "freeform", "text": command},
            "requires_navigation": True,
            "use_custom_layout": use_custom_layout,
            "custom_layout_hint": command if use_custom_layout else None,
        }

    def complete_text(self, *, system: str, prompt: str) -> str:
        del system, prompt
        return "mock response"


def complete_structured_output(
    llm: LLMClient,
    *,
    component: str,
    expected_type: str,
    system: str,
    prompt: str,
    schema: dict[str, Any],
    validator: Callable[[Any], T],
    max_attempts: int = _STRUCTURED_OUTPUT_ATTEMPTS,
    local_repair: Callable[[StructuredOutputAttempt], T | None] | None = None,
) -> T:
    """Request, retry, and validate a structured LLM response."""

    attempts: list[StructuredOutputAttempt] = []
    current_prompt = prompt
    request_mode = "schema"

    for attempt_index in range(1, max_attempts + 1):
        raw_response: str | None = None

        try:
            if request_mode in {"schema", "retry_schema"}:
                raw_response = _complete_json_raw(
                    llm, system=system, prompt=current_prompt, schema=schema
                )
            else:
                raw_response = llm.complete_text(system=system, prompt=current_prompt)
        except Exception as exc:
            failure = StructuredOutputAttempt(
                attempt=attempt_index,
                mode=request_mode,
                error=_format_exception(exc),
                raw_response=raw_response,
            )
            attempts.append(failure)
            if local_repair is not None:
                recovered = local_repair(failure)
                if recovered is not None:
                    return recovered
            request_mode = _next_retry_mode(failure)
            current_prompt = _next_retry_prompt(
                request_mode=request_mode,
                component=component,
                original_prompt=prompt,
                expected_type=expected_type,
                schema=schema,
                failure=failure,
            )
            continue

        try:
            payload = _parse_json_response(raw_response)
        except Exception as exc:
            failure = StructuredOutputAttempt(
                attempt=attempt_index,
                mode=request_mode,
                error=_format_exception(exc),
                raw_response=raw_response,
            )
            attempts.append(failure)
            if local_repair is not None:
                recovered = local_repair(failure)
                if recovered is not None:
                    return recovered
            request_mode = _next_retry_mode(failure)
            current_prompt = _next_retry_prompt(
                request_mode=request_mode,
                component=component,
                original_prompt=prompt,
                expected_type=expected_type,
                schema=schema,
                failure=failure,
            )
            continue

        try:
            return validator(payload)
        except Exception as exc:
            failure = StructuredOutputAttempt(
                attempt=attempt_index,
                mode=request_mode,
                error=_format_exception(exc),
                raw_response=raw_response,
                payload=payload,
            )
            attempts.append(failure)
            if local_repair is not None:
                recovered = local_repair(failure)
                if recovered is not None:
                    return recovered
            request_mode = _next_retry_mode(failure)
            current_prompt = _next_retry_prompt(
                request_mode=request_mode,
                component=component,
                original_prompt=prompt,
                expected_type=expected_type,
                schema=schema,
                failure=failure,
            )

    raise StructuredOutputError(
        component=component,
        expected_type=expected_type,
        model=_model_name_for_client(llm),
        client_label=_client_label_for_client(llm),
        attempts=attempts,
    )


def make_llm_client(provider: str, model: str, *, role: str = "default") -> LLMClient:
    if provider == "mock":
        return MockLLMClient()
    if provider == "openai":
        return OpenAIClient(model=model, timeout_seconds=openai_timeout_seconds_for_role(role))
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


def _openai_timeout_seconds() -> float:
    raw_timeout = os.environ.get("OPENAI_TIMEOUT_SECONDS")
    if raw_timeout is None or raw_timeout.strip() == "":
        return _DEFAULT_OPENAI_TIMEOUT_SECONDS
    return _parse_positive_timeout(raw_timeout, "OPENAI_TIMEOUT_SECONDS")


def openai_timeout_seconds_for_role(role: str) -> float:
    """Return the configured timeout for the given LLM role."""

    _load_dotenv_once()
    env_map = {
        "planner": ("INFENV_PLANNER_TIMEOUT_SECONDS", _DEFAULT_PLANNER_TIMEOUT_SECONDS),
        "navigator": ("INFENV_NAVIGATOR_TIMEOUT_SECONDS", _DEFAULT_NAVIGATOR_TIMEOUT_SECONDS),
    }
    env_key, role_default = env_map.get(
        role, ("OPENAI_TIMEOUT_SECONDS", _DEFAULT_OPENAI_TIMEOUT_SECONDS)
    )
    raw_timeout = os.environ.get(env_key)
    if raw_timeout is not None and raw_timeout.strip() != "":
        return _parse_positive_timeout(raw_timeout, env_key)

    if env_key != "OPENAI_TIMEOUT_SECONDS":
        fallback = os.environ.get("OPENAI_TIMEOUT_SECONDS")
        if fallback is not None and fallback.strip() != "":
            return _parse_positive_timeout(fallback, "OPENAI_TIMEOUT_SECONDS")
    return role_default


def planner_max_attempts() -> int:
    """Return the configured planner structured-output attempt count."""

    return _attempts_from_env("INFENV_PLANNER_MAX_ATTEMPTS", _DEFAULT_PLANNER_MAX_ATTEMPTS)


def navigator_max_attempts() -> int:
    """Return the configured navigator structured-output attempt count."""

    return _attempts_from_env("INFENV_NAVIGATOR_MAX_ATTEMPTS", _DEFAULT_NAVIGATOR_MAX_ATTEMPTS)


def _complete_json_raw(
    llm: LLMClient,
    *,
    system: str,
    prompt: str,
    schema: dict[str, Any],
) -> str:
    complete_json_raw = getattr(llm, "complete_json_raw", None)
    if callable(complete_json_raw):
        return complete_json_raw(system=system, prompt=prompt, schema=schema)
    payload = llm.complete_json(system=system, prompt=prompt, schema=schema)
    return json.dumps(payload, indent=2, sort_keys=True, default=str)


def _parse_json_response(raw_response: str) -> Any:
    text = raw_response.strip()
    if not text:
        raise ValueError("empty response payload")

    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        candidate = _extract_json_candidate(text)
        if candidate is None:
            raise ValueError(f"invalid JSON payload: {exc}") from exc

        try:
            return json.loads(candidate)
        except json.JSONDecodeError as candidate_exc:
            raise ValueError(f"invalid extracted JSON payload: {candidate_exc}") from candidate_exc


def _extract_json_candidate(text: str) -> str | None:
    fenced = _extract_fenced_json(text)
    if fenced is not None:
        return fenced

    decoder = json.JSONDecoder()
    for start_index, character in enumerate(text):
        if character not in "{[":
            continue
        try:
            payload, end_index = decoder.raw_decode(text[start_index:])
        except json.JSONDecodeError:
            continue
        if isinstance(payload, (dict, list)):
            candidate = text[start_index : start_index + end_index].strip()
            if candidate:
                return candidate
    return None


def _extract_fenced_json(text: str) -> str | None:
    fence_start = text.find("```")
    if fence_start == -1:
        return None

    fence_end = text.find("```", fence_start + 3)
    if fence_end == -1:
        return None

    candidate = text[fence_start + 3 : fence_end].strip()
    if candidate.lower().startswith("json"):
        candidate = candidate[4:].strip()
    return candidate or None


def _build_repair_prompt(
    *,
    component: str,
    original_prompt: str,
    expected_type: str,
    schema: dict[str, Any],
    raw_response: str | None,
    error: str,
) -> str:
    response_text = raw_response if raw_response else "<empty>"
    return (
        f"You are repairing a failed {component} response.\n\n"
        f"Original instruction:\n{original_prompt}\n\n"
        f"Previous {expected_type} response:\n{_truncate_text(response_text)}\n\n"
        f"Error:\n{error}\n\n"
        "Return only a single JSON object that matches this schema. "
        "Do not include markdown, code fences, or extra commentary.\n\n"
        f"Schema:\n{json.dumps(schema, indent=2, sort_keys=True)}"
    )


def _next_retry_prompt(
    *,
    request_mode: str,
    component: str,
    original_prompt: str,
    expected_type: str,
    schema: dict[str, Any],
    failure: StructuredOutputAttempt,
) -> str:
    if request_mode == "repair":
        return _build_repair_prompt(
            component=component,
            original_prompt=original_prompt,
            expected_type=expected_type,
            schema=schema,
            raw_response=failure.raw_response,
            error=failure.error,
        )
    return original_prompt


def _next_retry_mode(failure: StructuredOutputAttempt) -> str:
    if (
        failure.raw_response is None
        or not failure.raw_response.strip()
        or _looks_like_transport_timeout(failure.error)
        or _looks_like_empty_response(failure.error)
    ):
        return "retry_schema"
    return "repair"


def _truncate_text(text: str, *, limit: int = 6000) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "\n...[truncated]..."


def _format_exception(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"


def _looks_like_transport_timeout(error: str) -> bool:
    lowered = error.lower()
    return "timeout" in lowered or "timed out" in lowered


def _looks_like_empty_response(error: str) -> bool:
    lowered = error.lower()
    return "empty response" in lowered or "empty payload" in lowered


def _extract_openai_response_text(response: Any) -> str | None:
    payload = getattr(response, "output_text", None)
    if isinstance(payload, str) and payload.strip():
        return payload

    chunks: list[str] = []
    _collect_response_text(response, chunks)
    if not chunks:
        return None
    text = "\n".join(chunk for chunk in chunks if chunk).strip()
    return text or None


def _collect_response_text(value: Any, chunks: list[str]) -> None:
    if value is None:
        return

    if isinstance(value, str):
        if value.strip():
            chunks.append(value)
        return

    if isinstance(value, (list, tuple)):
        for item in value:
            _collect_response_text(item, chunks)
        return

    if isinstance(value, dict):
        for key in ("output_text", "output", "content", "text"):
            if key in value:
                _collect_response_text(value[key], chunks)
        return

    for attr in ("output_text", "output", "content", "text"):
        if hasattr(value, attr):
            _collect_response_text(getattr(value, attr), chunks)


def _response_shape_summary(response: Any) -> str:
    payload = response
    if hasattr(response, "model_dump") and callable(response.model_dump):
        try:
            payload = response.model_dump()
        except Exception:
            payload = response

    if isinstance(payload, dict):
        summary: dict[str, Any] = {"keys": sorted(payload)}
        for key in ("id", "model", "status", "output_text"):
            if key in payload:
                value = payload[key]
                summary[key] = (
                    value
                    if isinstance(value, (str, int, float, bool, type(None)))
                    else type(value).__name__
                )
        output = payload.get("output")
        if isinstance(output, (list, tuple)):
            summary["output_count"] = len(output)
            summary["output_types"] = [type(item).__name__ for item in output[:5]]
        elif output is not None:
            summary["output_type"] = type(output).__name__
        return json.dumps(summary, sort_keys=True, default=str)

    return _truncate_text(repr(payload), limit=400)


def _model_name_for_client(llm: LLMClient) -> str:
    model = getattr(llm, "model", None)
    return str(model) if model else "unknown"


def _client_label_for_client(llm: LLMClient) -> str:
    if isinstance(llm, MockLLMClient):
        return "mock client"
    if isinstance(llm, OpenAIClient):
        return "OpenAI-compatible client"
    return type(llm).__name__


def write_structured_output_artifacts(
    save_dir: Path,
    *,
    prefix: str,
    error: StructuredOutputError,
) -> None:
    """Write text and JSON artifacts for a structured-output failure."""

    write_text(save_dir / f"{prefix}_error.txt", str(error) + "\n")
    write_json(save_dir / f"{prefix}_error.json", error.to_dict())
    write_text(save_dir / f"{prefix}_raw_response.txt", error.raw_response_text())


def _attempts_from_env(env_key: str, default: int) -> int:
    _load_dotenv_once()
    raw_value = os.environ.get(env_key)
    if raw_value is None or raw_value.strip() == "":
        return default

    try:
        parsed = int(raw_value)
    except ValueError as exc:
        raise RuntimeError(f"{env_key} must be a positive integer") from exc

    if parsed <= 0:
        raise RuntimeError(f"{env_key} must be greater than 0")
    return parsed


def _parse_positive_timeout(raw_timeout: str, env_key: str) -> float:
    try:
        timeout_seconds = float(raw_timeout)
    except ValueError as exc:
        raise RuntimeError(f"{env_key} must be a positive number of seconds") from exc

    if timeout_seconds <= 0:
        raise RuntimeError(f"{env_key} must be greater than 0")
    return timeout_seconds


def _extract_command(prompt: str) -> str:
    for line in prompt.splitlines():
        stripped = line.strip()
        for prefix in ("command=", "prompt=", "mission="):
            if stripped.startswith(prefix):
                return stripped.split("=", 1)[1].strip()

    for prefix in ("command=", "prompt=", "mission="):
        if prefix in prompt:
            extracted = prompt.split(prefix, 1)[1].strip()
            return extracted.splitlines()[0].strip()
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


def _looks_like_goto_object(text: str) -> bool:
    return any(
        phrase in text
        for phrase in (
            "goto object",
            "go to object",
            "move to object",
            "move to the object",
            "reach the object",
            "approach object",
            "approach the object",
        )
    )


def _looks_like_goto_door(text: str) -> bool:
    return any(
        phrase in text
        for phrase in (
            "goto door",
            "go to door",
            "move to door",
            "move to the door",
            "approach door",
            "approach the door",
            "reach the door",
        )
    )


def _looks_like_fetch(text: str) -> bool:
    return any(
        phrase in text
        for phrase in (
            "fetch",
            "pick up",
            "pickup",
            "target object",
            "requested object",
            "requested item",
            "pick up the requested item",
            "pick up the target item",
            "choose the correct one",
            "choose the correct object",
            "select the correct object",
            "multiple objects",
        )
    )


def _looks_like_put_near(text: str) -> bool:
    if "put near" in text:
        return True
    if "next to" in text and any(verb in text for verb in ("put", "place", "move")):
        return True
    if "near another" in text and any(verb in text for verb in ("put", "place", "move")):
        return True
    return (
        any(verb in text for verb in ("put", "place", "move"))
        and any(object_phrase in text for object_phrase in ("object", "item"))
        and (" near " in text or "next to" in text)
    )


def _infer_scene_features(command: str) -> list[str]:
    text = command.lower()
    features: list[str] = []

    def add(feature: str) -> None:
        if feature not in features:
            features.append(feature)

    if (
        "door key" in text
        or "locked door" in text
        or (
            "door" in text
            and "key" in text
            and any(
                marker in text
                for marker in (
                    "room",
                    "goal",
                    "maze",
                    "lock",
                    "locked",
                    "unlock",
                    "gate",
                )
            )
        )
    ):
        add("door_key")
    if "lava crossing" in text or ("lava" in text and "crossing" in text):
        add("lava_crossing")
    elif "lava gap" in text:
        add("lava_gap")
    if any(
        phrase in text
        for phrase in (
            "obstructed maze",
            "blocked maze",
            "maze with obstacles",
            "obstacle maze",
            "blocked path",
            "obstructed path",
            "maze",
        )
    ):
        add("maze")
    if (
        "fetch" in text
        or _looks_like_fetch(text)
    ):
        add("fetch")
    if _looks_like_put_near(text):
        add("put_near")
    if any(
        phrase in text
        for phrase in (
            "dynamic obstacle",
            "moving obstacle",
            "moving obstacles",
            "obstacles",
            "hazards",
            "distractors",
        )
    ):
        add("obstacles")
    if "memory" in text:
        add("memory")
    return features


def _infer_task_shape(command: str) -> tuple[str, int | None, str | None, int]:
    text = command.lower()
    env_id = _extract_env_id(text)
    if env_id is not None:
        template = _template_from_env_id(env_id)
        return template, _size_for_template(template), env_id, _difficulty_from_text(text)

    features = _infer_scene_features(command)
    if len(features) > 1:
        return "custom", None, None, _difficulty_from_text(text)

    if "maze" in text and "door" in text and "key" in text and ("lock" in text or "locked" in text):
        template = "custom"
    elif (
        "door key" in text
        or "locked door" in text
        or "locked-room" in text
        or ("locked room" in text and "key" in text and "door" in text)
        or ("red key" in text and "door" in text and "goal behind the door" in text)
        or (
            "door" in text
            and "key" in text
            and (
                "room" in text
                or "goal" in text
                or "maze" in text
                or "lock" in text
                or "locked" in text
            )
        )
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
    elif _looks_like_goto_object(text):
        template = "goto_object"
    elif _looks_like_goto_door(text):
        template = "goto_door"
    elif _looks_like_put_near(text):
        template = "put_near"
    elif "red blue door" in text or "red-blue-door" in text:
        template = "red_blue_door"
    elif "lava gap" in text:
        template = "lava_gap"
    elif (
        "obstructed maze" in text
        or "blocked maze" in text
        or "maze with obstacles" in text
        or "obstacle maze" in text
        or "blocked path" in text
        or "obstructed path" in text
    ):
        template = "custom"
    elif "crossing" in text or "lava crossing" in text:
        template = "crossing"
    elif (
        "dynamic obstacle" in text
        or "moving obstacle" in text
        or "moving obstacles" in text
        or "moving hazards" in text
        or "maze with moving hazards" in text
    ):
        template = "dynamic_obstacles"
    elif "memory" in text:
        template = "memory"
    elif "playground" in text:
        template = "playground"
    elif _looks_like_fetch(text):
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

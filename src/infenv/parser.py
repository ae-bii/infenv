"""Deterministic prompt parsing into structured scene requests."""

from __future__ import annotations

import json
import os
import re
from enum import StrEnum
from typing import Any, Literal
from urllib import error, request as urllib_request

from pydantic import BaseModel, ConfigDict, Field

from infenv.registry.colors import DEFAULT_COLORS
from infenv.registry.colors import normalize_color
from infenv.registry.objects import OBJECT_DEFS
from infenv.openai_config import get_openai_responses_url
from infenv.openai_config import get_openai_timeout_seconds
from infenv.schema import GoalType


NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
}

SIZE_DEFAULTS = {
    "small": (16, 12),
    "medium": (24, 16),
    "large": (32, 20),
}

OBJECT_ALIASES = {
    "cup": "can",
    "goal tile": "goal",
    "goal zone": "goal",
}

PARSABLE_OBJECT_TYPES: tuple[str, ...] = tuple(
    str(object_type)
    for object_type in OBJECT_DEFS.keys()
    if object_type not in {"wall", "floor", "door"}
) + ("cup",)

PICKUPABLE_OBJECT_TYPES: tuple[str, ...] = ("key", "can", "cup", "box", "ball")

DEFAULT_MAZE_COLORS = DEFAULT_COLORS

LLM_PARSE_SYSTEM_PROMPT = """You translate user environment commands into a constrained JSON scene request.
Do not invent unsupported mechanics.
Valid families: rooms, maze, warehouse.
Valid colors: open strings; preferred palette: red, blue, green, yellow, purple, grey, orange, brown, pink, white, black.
Valid goals: pickup, reach_goal, unlock_door, goto_object, place_object.
Return only JSON."""
DEFAULT_LLM_MODEL = "gpt-4o-mini"
SCENE_REQUEST_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "family": {
            "type": "string",
            "enum": ["rooms", "maze", "warehouse"],
        },
        "width": {"type": "integer"},
        "height": {"type": "integer"},
        "num_rooms": {"type": "integer"},
        "locked_doors": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "color": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    "locked": {"type": "boolean"},
                    "location_hint": {
                        "type": "string",
                        "enum": ["any", "first_room", "second_room", "third_room", "behind_door"],
                    },
                },
                "required": ["color", "locked", "location_hint"],
            },
        },
        "objects": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "type": {"type": "string"},
                    "color": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    "location_hint": {
                        "type": "string",
                        "enum": ["any", "first_room", "second_room", "third_room", "behind_door"],
                    },
                    "on": {
                        "anyOf": [
                            {"type": "string"},
                            {"type": "null"},
                        ]
                    },
                    "pickup": {"type": "boolean"},
                },
                "required": ["type", "color", "location_hint", "on", "pickup"],
            },
        },
        "goal": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "type": {
                    "type": "string",
                    "enum": [
                        "pickup",
                        "reach_goal",
                        "unlock_door",
                        "goto_object",
                        "place_object",
                    ],
                },
                "target": {
                    "anyOf": [
                        {"type": "string"},
                        {"type": "null"},
                    ]
                },
                "target_type": {
                    "anyOf": [
                        {"type": "string"},
                        {"type": "null"},
                    ]
                },
                "required_item_type": {
                    "anyOf": [
                        {"type": "string"},
                        {"type": "null"},
                    ]
                },
            },
            "required": ["type", "target", "target_type", "required_item_type"],
        },
        "theme": {"type": "string"},
        "difficulty": {"type": "integer"},
        "seed": {"type": "integer"},
    },
    "required": [
        "family",
        "width",
        "height",
        "num_rooms",
        "locked_doors",
        "objects",
        "goal",
        "theme",
        "difficulty",
        "seed",
    ],
}


class Family(StrEnum):
    """Supported high-level world families for parsed requests."""

    ROOMS = "rooms"
    MAZE = "maze"
    WAREHOUSE = "warehouse"
    PLATFORM_LITE = "platform-lite"


class LocationHint(StrEnum):
    """Coarse placement hints for the generator."""

    ANY = "any"
    FIRST_ROOM = "first_room"
    SECOND_ROOM = "second_room"
    THIRD_ROOM = "third_room"
    BEHIND_DOOR = "behind_door"


class DoorRequest(BaseModel):
    """Parsed door request."""

    model_config = ConfigDict(extra="forbid", use_enum_values=True)

    color: str | None = None
    locked: bool = False
    location_hint: LocationHint = LocationHint.ANY


class ObjectRequest(BaseModel):
    """Parsed object request."""

    model_config = ConfigDict(extra="forbid", use_enum_values=True)

    type: str
    color: str | None = None
    location_hint: LocationHint = LocationHint.ANY
    on: str | None = None
    pickup: bool = False


class GoalRequest(BaseModel):
    """Parsed goal request."""

    model_config = ConfigDict(extra="forbid", use_enum_values=True)

    type: GoalType
    target: str | None = None
    target_type: str | None = None
    required_item_type: str | None = None


class SceneRequest(BaseModel):
    """Internal parsed prompt representation."""

    model_config = ConfigDict(extra="forbid", use_enum_values=True)

    family: Literal["rooms", "maze", "warehouse", "platform-lite"]
    width: int = 24
    height: int = 16
    num_rooms: int = 2
    locked_doors: list[DoorRequest] = Field(default_factory=list)
    objects: list[ObjectRequest] = Field(default_factory=list)
    goal: GoalRequest
    theme: str = "default"
    difficulty: int = 1
    seed: int = 0


def parse_prompt(prompt: str, seed: int = 0) -> SceneRequest:
    """Parse a free-form prompt into a structured scene request."""
    if _should_use_llm_parser():
        return parse_prompt_with_llm(prompt, seed=seed)
    return parse_prompt_deterministic(prompt, seed=seed)


def parse_prompt_deterministic(prompt: str, seed: int = 0) -> SceneRequest:
    """Parse a free-form prompt into a structured scene request deterministically."""
    normalized = _normalize_prompt(prompt)
    family = _detect_family(normalized)
    width, height = _detect_size(normalized, family)
    num_rooms = _detect_num_rooms(normalized, family)
    theme = _detect_theme(normalized, family)
    locked_doors = _detect_doors(normalized)
    objects = _detect_objects(normalized)
    maze_doors, maze_keys = _detect_maze_door_key_series(normalized, family)
    locked_doors = _dedupe_doors([*locked_doors, *maze_doors])
    objects = _dedupe_objects([*objects, *maze_keys])
    goal = _detect_goal(normalized)
    difficulty = _detect_difficulty(normalized, num_rooms, locked_doors)

    _apply_goal_hints(goal, objects)
    _ensure_goal_support_objects(goal, objects)

    return SceneRequest(
        family=family.value,
        width=width,
        height=height,
        num_rooms=num_rooms,
        locked_doors=locked_doors,
        objects=objects,
        goal=goal,
        theme=theme,
        difficulty=difficulty,
        seed=seed,
    )


def parse_prompt_with_llm(prompt: str, seed: int = 0) -> SceneRequest:
    """Parse a prompt with the optional LLM adapter, falling back when unavailable."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if os.environ.get("INFENV_USE_LLM") != "1" or not api_key:
        return parse_prompt_deterministic(prompt, seed=seed)

    payload = {
        "model": os.environ.get("INFENV_LLM_MODEL", DEFAULT_LLM_MODEL),
        "instructions": LLM_PARSE_SYSTEM_PROMPT,
        "input": f"seed={seed}\nprompt={prompt}",
        "text": {
            "format": {
                "type": "json_schema",
                "strict": True,
                "name": "scene_request",
                "schema": SCENE_REQUEST_JSON_SCHEMA,
            }
        },
    }

    try:
        response_payload = _openai_parse_request(payload, api_key)
        parsed = SceneRequest.model_validate_json(_extract_output_text(response_payload))
        return parsed.model_copy(update={"seed": seed})
    except (OSError, ValueError, json.JSONDecodeError, error.URLError):
        return parse_prompt_deterministic(prompt, seed=seed)


def _should_use_llm_parser() -> bool:
    return os.environ.get("INFENV_USE_LLM") == "1" and bool(os.environ.get("OPENAI_API_KEY"))


def _openai_parse_request(payload: dict[str, Any], api_key: str) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    http_request = urllib_request.Request(
        get_openai_responses_url(),
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib_request.urlopen(
        http_request,
        timeout=get_openai_timeout_seconds(),
    ) as response:
        return json.loads(response.read().decode("utf-8"))


def _extract_output_text(response_payload: dict[str, Any]) -> str:
    output_text = response_payload.get("output_text")
    if isinstance(output_text, str) and output_text.strip():
        return output_text

    output_items = response_payload.get("output", [])
    if not isinstance(output_items, list):
        raise ValueError("OpenAI response payload is missing text output")

    parts: list[str] = []
    for item in output_items:
        if not isinstance(item, dict):
            continue
        for content in item.get("content", []):
            if not isinstance(content, dict):
                continue
            text_value = content.get("text")
            if isinstance(text_value, str):
                parts.append(text_value)
            elif isinstance(text_value, dict) and isinstance(text_value.get("value"), str):
                parts.append(text_value["value"])

    if parts:
        return "".join(parts)
    raise ValueError("OpenAI response payload did not contain structured text output")


def _normalize_prompt(prompt: str) -> str:
    normalized = prompt.strip().lower()
    normalized = normalized.replace("-", " ")
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized


def _detect_family(prompt: str) -> Family:
    if "platform" in prompt:
        return Family.PLATFORM_LITE
    if "maze" in prompt:
        return Family.MAZE
    if "warehouse" in prompt:
        return Family.WAREHOUSE
    return Family.ROOMS


def _detect_size(prompt: str, family: Family) -> tuple[int, int]:
    for keyword, dimensions in SIZE_DEFAULTS.items():
        if keyword in prompt:
            return dimensions
    if family == Family.MAZE:
        return 20, 20
    return 24, 16


def _detect_num_rooms(prompt: str, family: Family) -> int:
    if family == Family.MAZE:
        return max(_match_number(prompt, r"(\w+)\s+rooms?"), 1)

    hyphen_pattern = r"\b(" + "|".join(NUMBER_WORDS) + r"|\d+)\s+room\b"
    plural_pattern = r"\b(" + "|".join(NUMBER_WORDS) + r"|\d+)\s+rooms\b"
    for pattern in (hyphen_pattern, plural_pattern):
        match = re.search(pattern, prompt)
        if match:
            return _parse_number_token(match.group(1))
    return 2 if family in {Family.ROOMS, Family.WAREHOUSE} else 1


def _detect_theme(prompt: str, family: Family) -> str:
    for theme in ("warehouse", "lab", "apartment", "office", "platform"):
        if theme in prompt:
            return theme
    return family.value


def _detect_doors(prompt: str) -> list[DoorRequest]:
    doors: list[DoorRequest] = []
    color_pattern = "|".join(re.escape(color) for color in DEFAULT_COLORS)
    patterns = (
        rf"\b(?:(?P<color>{color_pattern})\s+)?locked\s+door\b",
        rf"\blocked\s+(?P<color>{color_pattern})\s+door\b",
    )
    for pattern in patterns:
        for match in re.finditer(pattern, prompt):
            color = _parse_color(match.groupdict().get("color"))
            doors.append(DoorRequest(color=color, locked=True))

    if not doors and "door" in prompt and "locked" in prompt:
        doors.append(DoorRequest(locked=True))
    return _dedupe_doors(doors)


def _detect_objects(prompt: str) -> list[ObjectRequest]:
    description_text = prompt.split("goal:", maxsplit=1)[0].strip()
    objects: list[ObjectRequest] = []
    color_pattern = "|".join(re.escape(color) for color in DEFAULT_COLORS)

    for object_type in PARSABLE_OBJECT_TYPES:
        pattern = (
            rf"\b(?:(?P<color>{color_pattern})\s+)?{re.escape(object_type.replace('_', ' '))}\b"
        )
        for match in re.finditer(pattern, description_text):
            normalized_type = OBJECT_ALIASES.get(object_type, object_type)
            location_hint = _infer_location_hint(description_text, match.start())
            on = (
                "table"
                if normalized_type == "can"
                and ("on a table" in description_text or "on table" in description_text)
                else None
            )
            if on == "table":
                table_hint = _latest_location_hint_for_type(objects, "table")
                if table_hint is not None:
                    location_hint = _as_location_hint(table_hint)
            pickup = normalized_type in {"key", "can", "box"}
            objects.append(
                ObjectRequest(
                    type=normalized_type,
                    color=_parse_color(match.group("color")),
                    location_hint=location_hint,
                    on=on,
                    pickup=pickup,
                )
            )

    if "goal tile" in description_text and not any(obj.type == "goal" for obj in objects):
        objects.append(ObjectRequest(type="goal", location_hint=LocationHint.BEHIND_DOOR))

    return _dedupe_objects(objects)


def _detect_maze_door_key_series(
    prompt: str,
    family: Family,
) -> tuple[list[DoorRequest], list[ObjectRequest]]:
    if family != Family.MAZE:
        return [], []

    if any(obj.type == "key" and obj.color is not None for obj in _detect_objects(prompt)):
        return [], []

    if any(door.color is not None for door in _detect_doors(prompt)):
        return [], []

    door_count = _detect_plural_count(prompt, "door")
    key_count = _detect_plural_count(prompt, "key")
    pair_count = max(door_count, key_count)
    if pair_count <= 0:
        return [], []

    colors = _maze_color_series(pair_count)
    door_requests = [
        DoorRequest(color=colors[index], locked=True)
        for index in range(pair_count if door_count == 0 else door_count or pair_count)
    ]
    key_requests = [
        ObjectRequest(
            type="key",
            color=colors[index],
            location_hint=LocationHint.ANY,
            pickup=True,
        )
        for index in range(pair_count if key_count == 0 else key_count or pair_count)
    ]
    return door_requests, key_requests


def _detect_plural_count(prompt: str, noun: str) -> int:
    number_pattern = "|".join(NUMBER_WORDS)
    pattern = rf"\b(?P<count>(?:{number_pattern})|\d+)\s+{re.escape(noun)}s?\b"
    return sum(_parse_number_token(match.group("count")) for match in re.finditer(pattern, prompt))


def _maze_color_series(count: int) -> list[str]:
    if count <= 0:
        return []
    palette = list(DEFAULT_MAZE_COLORS)
    return [palette[index % len(palette)] for index in range(count)]


def _detect_goal(prompt: str) -> GoalRequest:
    goal_text = prompt.split("goal:", maxsplit=1)[1].strip() if "goal:" in prompt else prompt
    normalized_goal = goal_text.strip(". ")

    if "pick up" in normalized_goal or "pickup" in normalized_goal:
        target_type = _first_matching_pickupable_object_type(normalized_goal) or "can"
        return GoalRequest(type=GoalType.PICKUP, target=target_type, target_type=target_type)

    if "move" in normalized_goal and ("goal" in normalized_goal or "goal tile" in normalized_goal):
        target_type = _extract_move_target_type(normalized_goal) or "box"
        return GoalRequest(
            type=GoalType.PLACE_OBJECT,
            target="goal",
            target_type="goal",
            required_item_type=target_type,
        )

    if "unlock" in normalized_goal and "door" in normalized_goal:
        color = _first_matching_color(normalized_goal)
        target = f"{color}_door" if color else "door"
        return GoalRequest(type=GoalType.UNLOCK_DOOR, target=target, target_type="door")

    if _mentions_goal_destination(normalized_goal):
        return GoalRequest(type=GoalType.REACH_GOAL, target="goal", target_type="goal")

    if "reach goal" in normalized_goal or (
        "goal tile" in normalized_goal and "behind the door" in normalized_goal
    ):
        return GoalRequest(type=GoalType.REACH_GOAL, target="goal", target_type="goal")

    target_type = _first_matching_object_type(normalized_goal)
    if target_type:
        return GoalRequest(type=GoalType.GOTO_OBJECT, target=target_type, target_type=target_type)

    return GoalRequest(type=GoalType.GOTO_OBJECT, target="goal", target_type="goal")


def _mentions_goal_destination(normalized_goal: str) -> bool:
    if not any(
        phrase in normalized_goal
        for phrase in (
            "goal tile",
            "goal zone",
            "goal room",
            "goal area",
            "end of the maze",
            "end of maze",
            "at the end",
            "final room",
            "last room",
            "finish",
        )
    ):
        return False

    if any(
        phrase in normalized_goal
        for phrase in (
            "move",
            "moved",
            "place",
            "put",
            "bring",
            "pickup",
            "pick up",
        )
    ):
        return False

    return True


def _detect_difficulty(prompt: str, num_rooms: int, locked_doors: list[DoorRequest]) -> int:
    difficulty = 1
    if "small" not in prompt:
        difficulty += 1 if num_rooms >= 3 else 0
    if locked_doors:
        difficulty += 1
    if "maze" in prompt:
        difficulty += 1
    if "hard" in prompt:
        difficulty += 1
    return difficulty


def _infer_location_hint(prompt: str, start_index: int) -> LocationHint:
    nearby_phrases = {
        "first room": LocationHint.FIRST_ROOM,
        "second room": LocationHint.SECOND_ROOM,
        "third room": LocationHint.THIRD_ROOM,
        "behind the door": LocationHint.BEHIND_DOOR,
        "behind door": LocationHint.BEHIND_DOOR,
    }
    closest_match: tuple[int, LocationHint] | None = None

    for phrase, hint in nearby_phrases.items():
        search_start = 0
        while True:
            index = prompt.find(phrase, search_start)
            if index == -1:
                break
            distance = abs(index - start_index)
            if closest_match is None or distance < closest_match[0]:
                closest_match = (distance, hint)
            search_start = index + 1

    if closest_match is not None and closest_match[0] <= 80:
        return closest_match[1]
    return LocationHint.ANY


def _ensure_goal_support_objects(goal: GoalRequest, objects: list[ObjectRequest]) -> None:
    if goal.type == GoalType.PLACE_OBJECT and not any(obj.type == "goal" for obj in objects):
        objects.append(ObjectRequest(type="goal", location_hint=LocationHint.ANY))
    if goal.target_type == "goal" and not any(obj.type == "goal" for obj in objects):
        objects.append(ObjectRequest(type="goal", location_hint=LocationHint.BEHIND_DOOR))
    if (
        goal.type == GoalType.PICKUP
        and goal.target_type is not None
        and not any(obj.type == goal.target_type for obj in objects)
    ):
        objects.append(
            ObjectRequest(
                type=goal.target_type,
                location_hint=LocationHint.ANY,
                pickup=True,
            )
        )


def _apply_goal_hints(goal: GoalRequest, objects: list[ObjectRequest]) -> None:
    if goal.target_type is None:
        return

    if goal.type == GoalType.PICKUP:
        for obj in objects:
            if obj.type == goal.target_type and obj.type in {"key", "can", "box"}:
                obj.pickup = True
                return

    if goal.type == GoalType.REACH_GOAL:
        for obj in objects:
            if obj.type == "goal":
                obj.location_hint = LocationHint.BEHIND_DOOR


def _dedupe_objects(objects: list[ObjectRequest]) -> list[ObjectRequest]:
    deduped: list[ObjectRequest] = []
    seen: set[tuple[str, str | None, str, str | None, bool]] = set()

    for obj in objects:
        key = (
            obj.type,
            _color_value(obj.color),
            _location_hint_value(obj.location_hint),
            obj.on,
            obj.pickup,
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(obj)

    return deduped


def _first_matching_color(text: str) -> str | None:
    for color in DEFAULT_COLORS:
        if color in text:
            return color
    return None


def _first_matching_object_type(text: str) -> str | None:
    normalized_text = _normalize_prompt(text)
    for object_type in PARSABLE_OBJECT_TYPES:
        if re.search(rf"\b{re.escape(object_type.replace('_', ' '))}\b", normalized_text):
            return OBJECT_ALIASES.get(object_type, object_type)
    return None


def _first_matching_pickupable_object_type(text: str) -> str | None:
    normalized_text = _normalize_prompt(text)
    for object_type in PICKUPABLE_OBJECT_TYPES:
        if re.search(rf"\b{re.escape(object_type)}\b", normalized_text):
            return OBJECT_ALIASES.get(object_type, object_type)
    return None


def _match_number(text: str, pattern: str) -> int:
    match = re.search(pattern, text)
    if not match:
        return 0
    token = match.group(1)
    if token.isdigit():
        return int(token)
    return NUMBER_WORDS.get(token, 0)


def _extract_move_target_type(text: str) -> str | None:
    move_patterns = (
        r"(key|can|cup|box)\s+that must be moved",
        r"move\s+(?:the\s+)?(key|can|cup|box)",
        r"moved\s+to\s+a\s+goal tile.*?(key|can|cup|box)",
    )
    for pattern in move_patterns:
        match = re.search(pattern, text)
        if match:
            return OBJECT_ALIASES.get(match.group(1), match.group(1))
    return _first_matching_object_type(text)


def _parse_color(color: str | None) -> str | None:
    return normalize_color(color)


def _latest_location_hint_for_type(
    objects: list[ObjectRequest],
    object_type: str,
) -> LocationHint | str | None:
    for obj in reversed(objects):
        if obj.type == object_type:
            return obj.location_hint
    return None


def _as_location_hint(location_hint: LocationHint | str) -> LocationHint:
    if isinstance(location_hint, LocationHint):
        return location_hint
    return LocationHint(location_hint)


def _parse_number_token(token: str) -> int:
    if token.isdigit():
        return int(token)
    return NUMBER_WORDS.get(token, 0)


def _dedupe_doors(doors: list[DoorRequest]) -> list[DoorRequest]:
    deduped: list[DoorRequest] = []
    seen: set[tuple[str | None, bool, str]] = set()

    for door in doors:
        key = (
            _color_value(door.color),
            door.locked,
            _location_hint_value(door.location_hint),
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(door)

    return deduped


def _color_value(color: str | None) -> str | None:
    return color


def _location_hint_value(location_hint: LocationHint | str) -> str:
    if isinstance(location_hint, LocationHint):
        return location_hint.value
    return location_hint

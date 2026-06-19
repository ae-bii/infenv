"""Deterministic prompt parsing into structured scene requests."""

from __future__ import annotations

import json
import os
import re
from enum import StrEnum
from typing import Any, Literal
from urllib import error, request as urllib_request

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from infenv.registry.colors import DEFAULT_COLORS
from infenv.registry.colors import normalize_color
from infenv.registry.objects import OBJECT_DEFS
from infenv.openai_config import get_openai_responses_url
from infenv.openai_config import get_openai_timeout_seconds
from infenv.schema import GoalExpr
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

TASK_REQUEST_LLM_SYSTEM_PROMPT = """You translate natural-language environment requests into a MiniGrid-style TaskRequest JSON.

You may choose one template from:
empty, door_key, unlock, unlock_pickup, blocked_unlock_pickup, key_corridor,
locked_room, four_rooms, multi_room, goto_object, goto_door, fetch, put_near,
red_blue_door, lava_gap, crossing, dynamic_obstacles, memory, playground.

Supported object types:
wall, door, key, ball, box, goal, lava, water, bridge, table, can,
moving_obstacle, distractor.

Supported colors:
red, blue, green, yellow, purple, grey, orange, brown, pink, white, black.
If the user gives another color, preserve it as a string.

Supported goal predicates:
at, adjacent, has, open, unlocked, picked_up, object_near, object_on,
reached, avoid.

Use compositional goals:
- predicate
- and
- or
- not
- sequence

Return only JSON. Do not include commentary.
Prefer solvable tasks.
Set difficulty from 1 to 5.
Use num_distractors and num_obstacles for clutter."""
LLM_PARSE_SYSTEM_PROMPT = TASK_REQUEST_LLM_SYSTEM_PROMPT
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

    def to_task_request(self, mission: str | None = None) -> "TaskRequest":
        """Convert the legacy scene request into the richer task request."""
        return TaskRequest.from_scene_request(self, mission=mission)


class TaskRequest(BaseModel):
    """Richer request model used by future template-aware parsing."""

    model_config = ConfigDict(extra="forbid", use_enum_values=True)

    template: str
    width: int = 8
    height: int = 8
    difficulty: int = 1
    seed: int = 0
    mission: str
    colors: list[str] = Field(default_factory=list)
    object_types: list[str] = Field(default_factory=list)
    num_rooms: int | None = None
    num_objects: int | None = None
    num_distractors: int = 0
    num_obstacles: int = 0
    requires_key: bool = False
    has_locked_door: bool = False
    has_lava: bool = False
    has_dynamic_obstacles: bool = False
    partial_observability: bool = False
    memory: bool = False
    goal_expr: GoalExpr | None = None

    @model_validator(mode="after")
    def normalize_task_request(self) -> "TaskRequest":
        self.template = str(self.template).strip().lower()
        self.mission = str(self.mission).strip()
        self.colors = _normalize_color_list(self.colors)
        self.object_types = _normalize_object_type_list(self.object_types)
        return self

    def to_scene_request(self) -> SceneRequest:
        """Convert back to the legacy request model using the mission prompt."""
        return parse_prompt_deterministic(self.mission, seed=self.seed)

    @classmethod
    def from_scene_request(
        cls,
        scene_request: SceneRequest,
        mission: str | None = None,
    ) -> "TaskRequest":
        """Build a task request from a legacy scene request."""
        return task_request_from_scene_request(scene_request, mission=mission)


TASK_REQUEST_JSON_SCHEMA: dict[str, Any] = TaskRequest.model_json_schema()


def parse_prompt(prompt: str, seed: int = 0) -> SceneRequest:
    """Parse a free-form prompt into a structured scene request."""
    if _should_use_llm_parser():
        return parse_prompt_with_llm(prompt, seed=seed)
    return parse_prompt_deterministic(prompt, seed=seed)


def parse_task_request(prompt: str, seed: int = 0) -> TaskRequest:
    """Parse a prompt into the richer task request representation."""
    if _should_use_llm_parser():
        return parse_task_request_with_llm(prompt, seed=seed)
    return parse_task_request_deterministic(prompt, seed=seed)


def parse_task_request_deterministic(prompt: str, seed: int = 0) -> TaskRequest:
    """Parse a prompt into TaskRequest using the deterministic parser."""
    return task_request_from_scene_request(
        parse_prompt_deterministic(prompt, seed=seed), mission=prompt
    )


def parse_task_request_with_llm(prompt: str, seed: int = 0) -> TaskRequest:
    """Parse a prompt into TaskRequest using the optional LLM adapter."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if os.environ.get("INFENV_USE_LLM") != "1" or not api_key:
        return parse_task_request_deterministic(prompt, seed=seed)

    payload = {
        "model": os.environ.get("INFENV_LLM_MODEL", DEFAULT_LLM_MODEL),
        "instructions": TASK_REQUEST_LLM_SYSTEM_PROMPT,
        "input": f"seed={seed}\nprompt={prompt}",
        "text": {
            "format": {
                "type": "json_schema",
                "strict": True,
                "name": "task_request",
                "schema": TASK_REQUEST_JSON_SCHEMA,
            }
        },
    }

    try:
        response_payload = _openai_parse_request(payload, api_key)
        parsed_payload = _parse_llm_json_payload(response_payload)
        return _task_request_payload_to_request(parsed_payload, prompt=prompt, seed=seed)
    except (
        OSError,
        ValueError,
        ValidationError,
        json.JSONDecodeError,
        error.URLError,
    ):
        return parse_task_request_deterministic(prompt, seed=seed)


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
        "instructions": TASK_REQUEST_LLM_SYSTEM_PROMPT,
        "input": f"seed={seed}\nprompt={prompt}",
        "text": {
            "format": {
                "type": "json_schema",
                "strict": True,
                "name": "task_request",
                "schema": TASK_REQUEST_JSON_SCHEMA,
            }
        },
    }

    try:
        response_payload = _openai_parse_request(payload, api_key)
        parsed_payload = _parse_llm_json_payload(response_payload)
        if "template" in parsed_payload:
            return _task_request_payload_to_scene_request(parsed_payload, prompt=prompt, seed=seed)
        if "family" in parsed_payload:
            parsed = SceneRequest.model_validate(parsed_payload)
            return parsed.model_copy(update={"seed": seed})
        raise ValueError("OpenAI response payload did not contain a task or scene request")
    except (OSError, ValueError, ValidationError, json.JSONDecodeError, error.URLError):
        return parse_prompt_deterministic(prompt, seed=seed)


def task_request_from_scene_request(
    scene_request: SceneRequest,
    *,
    mission: str | None = None,
) -> TaskRequest:
    """Convert a legacy scene request into a richer task request."""
    mission_text = mission if mission is not None else _summarize_scene_request(scene_request)
    return TaskRequest(
        template=_infer_template_name(scene_request, mission_text),
        width=scene_request.width,
        height=scene_request.height,
        difficulty=scene_request.difficulty,
        seed=scene_request.seed,
        mission=mission_text,
        colors=_scene_request_colors(scene_request),
        object_types=_scene_request_object_types(scene_request),
        num_rooms=scene_request.num_rooms,
        num_objects=len(scene_request.objects),
        num_distractors=_scene_request_distractor_count(scene_request),
        num_obstacles=_scene_request_obstacle_count(scene_request),
        requires_key=_scene_request_requires_key(scene_request),
        has_locked_door=bool(scene_request.locked_doors),
        has_lava=any(obj.type == "lava" for obj in scene_request.objects),
        has_dynamic_obstacles=any(obj.type == "moving_obstacle" for obj in scene_request.objects),
        partial_observability=False,
        memory=False,
        goal_expr=_goal_request_to_goal_expr(scene_request.goal),
    )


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


def _parse_llm_json_payload(response_payload: dict[str, Any]) -> dict[str, Any]:
    raw_text = _extract_output_text(response_payload)
    parsed_payload = json.loads(raw_text)
    if not isinstance(parsed_payload, dict):
        raise ValueError("OpenAI response payload must be a JSON object")
    return parsed_payload


def _task_request_payload_to_request(
    parsed_payload: dict[str, Any],
    *,
    prompt: str,
    seed: int,
) -> TaskRequest:
    payload = dict(parsed_payload)
    payload.setdefault("seed", seed)
    payload.setdefault("mission", prompt)
    request = TaskRequest.model_validate(payload)
    return request.model_copy(update={"seed": seed, "mission": prompt})


def _task_request_payload_to_scene_request(
    parsed_payload: dict[str, Any],
    *,
    prompt: str,
    seed: int,
) -> SceneRequest:
    task_request = _task_request_payload_to_request(parsed_payload, prompt=prompt, seed=seed)
    return task_request.to_scene_request()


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


def _infer_template_name(scene_request: SceneRequest, prompt_text: str | None = None) -> str:
    """Best-effort template label for a legacy request."""
    if prompt_text is not None:
        inferred = _infer_wave1_template_name(prompt_text, scene_request)
        if inferred is not None:
            return inferred
    return scene_request.family


def _infer_wave1_template_name(
    prompt_text: str,
    scene_request: SceneRequest,
) -> str | None:
    normalized = _normalize_prompt(prompt_text)
    goal = scene_request.goal
    target_type = (goal.target_type or "").strip().lower() if goal.target_type is not None else ""

    if "empty" in normalized and "room" in normalized:
        return "empty"

    if "four rooms" in normalized or "four room" in normalized:
        return "four_rooms"

    if "multi room" in normalized or "multi-room" in normalized or "chain of rooms" in normalized:
        return "multi_room"

    if "put near" in normalized or "next to" in normalized or "beside" in normalized:
        return "put_near"

    if "fetch" in normalized:
        return "fetch"

    if "door key" in normalized or "door_key" in normalized or "key task" in normalized:
        return "door_key"

    if "unlock" in normalized and "pick up" in normalized:
        return "unlock_pickup"

    if "unlock" in normalized and "door" in normalized:
        return "unlock"

    if (
        "red" in normalized
        and "blue" in normalized
        and "door" in normalized
        and ("then" in normalized or "sequence" in normalized or "open" in normalized)
    ):
        return "red_blue_door"

    if "goto door" in normalized or ("go to" in normalized and target_type == "door"):
        return "goto_door"

    if "goto object" in normalized or "go to" in normalized:
        return "goto_object"

    if "locked room" in normalized:
        return "locked_room"

    if "key corridor" in normalized or "corridor" in normalized:
        return "key_corridor"

    if "playground" in normalized:
        return "playground"

    return None


def _goal_request_to_goal_expr(goal: GoalRequest) -> GoalExpr | None:
    """Map a legacy goal request to a simple compositional goal expression."""
    goal_type = goal.type
    if goal_type == GoalType.PICKUP:
        target = goal.target or goal.target_type or "object"
        return GoalExpr(kind="predicate", predicate="picked_up", args={"object": target})

    if goal_type == GoalType.GOTO_OBJECT:
        target = goal.target or goal.target_type or "object"
        return GoalExpr(kind="predicate", predicate="adjacent", args={"object": target})

    if goal_type == GoalType.GOTO_POSITION:
        return GoalExpr(kind="predicate", predicate="at", args={"position": (0, 0)})

    if goal_type == GoalType.UNLOCK_DOOR:
        target = goal.target or goal.target_type or "door"
        return GoalExpr(kind="predicate", predicate="unlocked", args={"object": target})

    if goal_type == GoalType.REACH_GOAL:
        target = goal.target or goal.target_type or "goal"
        return GoalExpr(kind="predicate", predicate="reached", args={"object": target})

    if goal_type == GoalType.PLACE_OBJECT:
        required_item = goal.required_item_type or goal.target_type or goal.target or "object"
        target = goal.target or "goal"
        return GoalExpr(
            kind="sequence",
            children=[
                GoalExpr(
                    kind="predicate",
                    predicate="picked_up",
                    args={"object": required_item},
                ),
                GoalExpr(
                    kind="predicate",
                    predicate="object_on",
                    args={"object": required_item, "target": target},
                ),
            ],
        )

    return None


def _normalize_color_list(colors: list[str]) -> list[str]:
    normalized: list[str] = []
    seen: set[str] = set()
    for color in colors:
        value = normalize_color(color)
        if value is None or value in seen:
            continue
        seen.add(value)
        normalized.append(value)
    return normalized


def _normalize_object_type_list(object_types: list[str]) -> list[str]:
    normalized: list[str] = []
    seen: set[str] = set()
    for object_type in object_types:
        value = str(object_type).strip().lower()
        value = OBJECT_ALIASES.get(value, value)
        if not value or value in seen:
            continue
        seen.add(value)
        normalized.append(value)
    return normalized


def _scene_request_colors(scene_request: SceneRequest) -> list[str]:
    colors: list[str] = []
    seen: set[str] = set()
    for door in scene_request.locked_doors:
        if door.color is None:
            continue
        color = normalize_color(door.color)
        if color is None or color in seen:
            continue
        seen.add(color)
        colors.append(color)
    for obj in scene_request.objects:
        if obj.color is None:
            continue
        color = normalize_color(obj.color)
        if color is None or color in seen:
            continue
        seen.add(color)
        colors.append(color)
    return colors


def _scene_request_object_types(scene_request: SceneRequest) -> list[str]:
    object_types: list[str] = []
    seen: set[str] = set()
    for obj in scene_request.objects:
        object_type = OBJECT_ALIASES.get(obj.type, obj.type)
        if object_type in seen:
            continue
        seen.add(object_type)
        object_types.append(object_type)

    goal = scene_request.goal
    for reference in (goal.target_type, goal.required_item_type, goal.target):
        if not reference:
            continue
        object_type = OBJECT_ALIASES.get(reference, reference)
        if object_type in seen:
            continue
        seen.add(object_type)
        object_types.append(object_type)

    return object_types


def _scene_request_distractor_count(scene_request: SceneRequest) -> int:
    return sum(1 for obj in scene_request.objects if obj.type == "distractor")


def _scene_request_obstacle_count(scene_request: SceneRequest) -> int:
    obstacle_types = {"lava", "water", "moving_obstacle"}
    return sum(1 for obj in scene_request.objects if obj.type in obstacle_types)


def _scene_request_requires_key(scene_request: SceneRequest) -> bool:
    if scene_request.locked_doors:
        return True
    return scene_request.goal.type == GoalType.UNLOCK_DOOR


def _summarize_scene_request(scene_request: SceneRequest) -> str:
    parts: list[str] = []
    room_label = f"{scene_request.num_rooms}-room " if scene_request.num_rooms > 1 else ""
    parts.append(f"make a {room_label}{scene_request.family}".strip())

    details: list[str] = []
    for door in scene_request.locked_doors:
        descriptor = []
        if door.color:
            descriptor.append(door.color)
        if door.locked:
            descriptor.append("locked")
        descriptor.append("door")
        details.append(" ".join(descriptor))

    for obj in scene_request.objects:
        details.append(_describe_object_request(obj.type, obj.color, obj.on))

    if details:
        parts.append("with " + ", ".join(details))

    parts.append(f"Goal: {_summarize_goal_request(scene_request.goal)}")
    return ". ".join(part for part in parts if part)


def _describe_object_request(
    object_type: str,
    color: str | None,
    on: str | None,
) -> str:
    parts: list[str] = []
    if color:
        parts.append(color)
    if object_type == "goal":
        parts.append("goal tile")
    else:
        parts.append(object_type.replace("_", " "))
    if on is not None:
        parts.append(f"on {on.replace('_', ' ')}")
    return " ".join(parts)


def _summarize_goal_request(goal: GoalRequest) -> str:
    goal_type = goal.type
    if goal_type == GoalType.PICKUP:
        target = goal.target_type or goal.target or "object"
        return f"pick up the {target.replace('_', ' ')}"
    if goal_type == GoalType.REACH_GOAL:
        return "reach the goal"
    if goal_type == GoalType.UNLOCK_DOOR:
        target = goal.target or goal.target_type or "door"
        return f"unlock the {target.replace('_', ' ')}"
    if goal_type == GoalType.GOTO_OBJECT:
        target = goal.target_type or goal.target or "object"
        return f"go to the {target.replace('_', ' ')}"
    if goal_type == GoalType.PLACE_OBJECT:
        item = goal.required_item_type or goal.target_type or goal.target or "object"
        target = goal.target or "goal"
        return f"place the {item.replace('_', ' ')} on the {target.replace('_', ' ')}"
    return str(getattr(goal_type, "value", goal_type))

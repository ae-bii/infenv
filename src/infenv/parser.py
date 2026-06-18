"""Deterministic prompt parsing into structured scene requests."""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from infenv.schema import Color, GoalType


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

    color: Color | None = None
    locked: bool = False
    location_hint: LocationHint = LocationHint.ANY


class ObjectRequest(BaseModel):
    """Parsed object request."""

    model_config = ConfigDict(extra="forbid", use_enum_values=True)

    type: str
    color: Color | None = None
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
    normalized = _normalize_prompt(prompt)
    family = _detect_family(normalized)
    width, height = _detect_size(normalized, family)
    num_rooms = _detect_num_rooms(normalized, family)
    theme = _detect_theme(normalized, family)
    locked_doors = _detect_doors(normalized)
    objects = _detect_objects(normalized)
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
    color_pattern = "|".join(color.value for color in Color)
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
    object_types = ("key", "table", "can", "box", "goal", "switch", "cup")
    color_pattern = "|".join(color.value for color in Color)

    for object_type in object_types:
        pattern = rf"\b(?:(?P<color>{color_pattern})\s+)?{re.escape(object_type)}\b"
        for match in re.finditer(pattern, description_text):
            normalized_type = OBJECT_ALIASES.get(object_type, object_type)
            location_hint = _infer_location_hint(description_text, match.start())
            on = "table" if normalized_type == "can" and "on a table" in description_text else None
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


def _detect_goal(prompt: str) -> GoalRequest:
    goal_text = prompt.split("goal:", maxsplit=1)[1].strip() if "goal:" in prompt else prompt
    normalized_goal = goal_text.strip(". ")

    if "pick up" in normalized_goal or "pickup" in normalized_goal:
        target_type = _first_matching_object_type(normalized_goal) or "can"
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

    if "reach goal" in normalized_goal or (
        "goal tile" in normalized_goal and "behind the door" in normalized_goal
    ):
        return GoalRequest(type=GoalType.REACH_GOAL, target="goal", target_type="goal")

    target_type = _first_matching_object_type(normalized_goal)
    if target_type:
        return GoalRequest(type=GoalType.GOTO_OBJECT, target=target_type, target_type=target_type)

    return GoalRequest(type=GoalType.GOTO_OBJECT, target="goal", target_type="goal")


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
    for color in Color:
        if color.value in text:
            return color.value
    return None


def _first_matching_object_type(text: str) -> str | None:
    for object_type in ("key", "can", "cup", "box", "goal", "switch", "table"):
        if object_type in text:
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


def _parse_color(color: str | None) -> Color | None:
    if color is None:
        return None
    return Color(color)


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


def _color_value(color: Color | str | None) -> str | None:
    if isinstance(color, Color):
        return color.value
    return color


def _location_hint_value(location_hint: LocationHint | str) -> str:
    if isinstance(location_hint, LocationHint):
        return location_hint.value
    return location_hint

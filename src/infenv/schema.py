"""Pydantic models for infenv scene specifications."""

from __future__ import annotations

from enum import StrEnum
from typing import Any
from typing import Literal
from typing import TypeAlias

from pydantic import BaseModel, ConfigDict, Field, model_validator

from infenv.registry.colors import DEFAULT_COLORS
from infenv.registry.colors import normalize_color
from infenv.registry.goals import GOAL_DEFS
from infenv.registry.goals import get_goal_def
from infenv.registry.objects import OBJECT_DEFS
from infenv.registry.objects import get_object_def
from infenv.registry.objects import is_known_object_type


Position: TypeAlias = tuple[int, int]
Rect: TypeAlias = tuple[int, int, int, int]


class Color(StrEnum):
    """Supported key and door colors."""

    RED = "red"
    BLUE = "blue"
    GREEN = "green"
    YELLOW = "yellow"


class EntityType(StrEnum):
    """Supported object and tile entities."""

    WALL = "wall"
    FLOOR = "floor"
    DOOR = "door"
    KEY = "key"
    BALL = "ball"
    BOX = "box"
    GOAL = "goal"
    LAVA = "lava"
    WATER = "water"
    BRIDGE = "bridge"
    TABLE = "table"
    CAN = "can"
    MOVING_OBSTACLE = "moving_obstacle"
    DISTRACTOR = "distractor"
    SWITCH = "switch"


class GoalType(StrEnum):
    """Supported objective types."""

    GOTO_OBJECT = "goto_object"
    GOTO_POSITION = "goto_position"
    PICKUP = "pickup"
    UNLOCK_DOOR = "unlock_door"
    PLACE_OBJECT = "place_object"
    REACH_GOAL = "reach_goal"


class GoalPredicate(StrEnum):
    """Supported goal expression predicates."""

    AT = "at"
    ADJACENT = "adjacent"
    HAS = "has"
    OPEN = "open"
    UNLOCKED = "unlocked"
    PICKED_UP = "picked_up"
    OBJECT_NEAR = "object_near"
    OBJECT_ON = "object_on"
    REACHED = "reached"
    AVOID = "avoid"


VALID_COLORS = DEFAULT_COLORS
VALID_ENTITY_TYPES = tuple(OBJECT_DEFS.keys())
VALID_GOAL_TYPES = tuple(GOAL_DEFS.keys())
VALID_GOAL_PREDICATES = tuple(predicate.value for predicate in GoalPredicate)


class InfEnvModel(BaseModel):
    """Shared model configuration."""

    model_config = ConfigDict(extra="forbid", use_enum_values=True)


class RoomSpec(InfEnvModel):
    """Rectangular room definition."""

    id: str
    rect: Rect

    @model_validator(mode="after")
    def validate_rect(self) -> "RoomSpec":
        _, _, width, height = self.rect
        if width <= 0 or height <= 0:
            raise ValueError("room rect width and height must be positive")
        return self


class DoorSpec(InfEnvModel):
    """Door connecting two rooms."""

    id: str
    position: Position
    color: str | None = None
    locked: bool = False
    connects: tuple[str, str]

    @model_validator(mode="after")
    def validate_connects(self) -> "DoorSpec":
        self.color = normalize_color(str(self.color) if self.color is not None else None)
        if self.connects[0] == self.connects[1]:
            raise ValueError("door must connect two distinct rooms")
        return self


class ObjectSpec(InfEnvModel):
    """Interactive or structural object in the world."""

    id: str
    type: str
    position: Position
    color: str | None = None
    state: dict[str, object] = Field(default_factory=dict)
    contains: str | None = None
    on: str | None = None
    pickup: bool | None = None

    @model_validator(mode="after")
    def validate_object(self) -> "ObjectSpec":
        self.type = str(self.type).strip().lower()
        if not is_known_object_type(self.type):
            raise ValueError(f"unknown object type: {self.type}")

        self.color = normalize_color(str(self.color) if self.color is not None else None)
        if self.pickup is None:
            object_def = get_object_def(self.type)
            self.pickup = object_def.pickupable if object_def is not None else False
        else:
            self.pickup = bool(self.pickup)
        return self


class AgentSpec(InfEnvModel):
    """Agent spawn and inventory state."""

    position: Position
    inventory: list[str] = Field(default_factory=list)


class GoalSpec(InfEnvModel):
    """Scene objective definition."""

    type: str
    target: str | None = None
    position: Position | None = None
    required_item: str | None = None

    @model_validator(mode="after")
    def validate_goal_shape(self) -> "GoalSpec":
        self.type = str(self.type).strip().lower()
        goal_def = get_goal_def(self.type)
        if goal_def is None:
            raise ValueError(f"unknown goal type: {self.type}")

        if goal_def.needs_position and self.position is None:
            raise ValueError("goto_position goal requires a position")
        if goal_def.needs_target and self.target is None:
            raise ValueError(f"{self.type} goal requires a target")
        if goal_def.needs_required_item and self.required_item is None:
            raise ValueError("place_object goal requires required_item")
        return self


class GoalExpr(InfEnvModel):
    """Composable goal expression."""

    kind: Literal["predicate", "and", "or", "not", "sequence"]
    predicate: str | None = None
    args: dict[str, object] = Field(default_factory=dict)
    children: list["GoalExpr"] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_goal_expr(self) -> "GoalExpr":
        object.__setattr__(self, "kind", str(self.kind).strip().lower())
        if self.kind not in {"predicate", "and", "or", "not", "sequence"}:
            raise ValueError(f"unknown goal expression kind: {self.kind}")

        if self.predicate is not None:
            object.__setattr__(self, "predicate", str(self.predicate).strip().lower())

        if self.kind == "predicate":
            if self.predicate is None:
                raise ValueError("predicate goal expression requires predicate")
            if self.predicate not in VALID_GOAL_PREDICATES:
                raise ValueError(f"unknown goal predicate: {self.predicate}")
            if self.children:
                raise ValueError("predicate goal expression cannot have children")
        else:
            if self.predicate is not None:
                raise ValueError(f"{self.kind} goal expression cannot define predicate")
            if not self.children:
                raise ValueError(f"{self.kind} goal expression requires children")
            if self.kind == "not" and len(self.children) != 1:
                raise ValueError("not goal expression requires exactly one child")

        return self


class SceneSpec(InfEnvModel):
    """Full intermediate scene specification."""

    name: str
    seed: int = 0
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    theme: str = "default"
    rooms: list[RoomSpec] = Field(default_factory=list)
    doors: list[DoorSpec] = Field(default_factory=list)
    objects: list[ObjectSpec] = Field(default_factory=list)
    agent: AgentSpec
    goal: GoalSpec | None = None
    goal_expr: GoalExpr | None = None
    mission: str | None = None

    @model_validator(mode="after")
    def validate_references(self) -> "SceneSpec":
        if (self.goal is None) == (self.goal_expr is None):
            raise ValueError("exactly one of goal or goal_expr must be present")
        if self.goal_expr is not None and self.mission is None:
            raise ValueError("goal_expr scenes require a mission")

        room_ids = {room.id for room in self.rooms}
        object_ids = {obj.id for obj in self.objects}
        known_ids = object_ids | {door.id for door in self.doors}

        if len(room_ids) != len(self.rooms):
            raise ValueError("room ids must be unique")
        if len(object_ids) != len(self.objects):
            raise ValueError("object ids must be unique")
        if len({door.id for door in self.doors}) != len(self.doors):
            raise ValueError("door ids must be unique")

        for door in self.doors:
            missing_rooms = [room_id for room_id in door.connects if room_id not in room_ids]
            if missing_rooms:
                raise ValueError(f"door {door.id} references unknown rooms: {missing_rooms}")
            self._validate_in_bounds(door.position, f"door {door.id}")

        for obj in self.objects:
            self._validate_in_bounds(obj.position, f"object {obj.id}")
            if obj.on is not None and obj.on not in object_ids:
                raise ValueError(f"object {obj.id} references unknown support object: {obj.on}")
            if obj.contains is not None:
                if obj.contains not in object_ids:
                    raise ValueError(
                        f"object {obj.id} references unknown contained object: {obj.contains}"
                    )
                if obj.contains == obj.id:
                    raise ValueError(f"object {obj.id} cannot contain itself")

        self._validate_in_bounds(self.agent.position, "agent")

        for item_id in self.agent.inventory:
            if item_id not in object_ids:
                raise ValueError(f"agent inventory references unknown object: {item_id}")

        if self.goal is not None:
            if self.goal.position is not None:
                self._validate_in_bounds(self.goal.position, "goal position")
            if self.goal.target is not None and self.goal.target not in known_ids:
                raise ValueError(f"goal references unknown target: {self.goal.target}")
            if self.goal.required_item is not None and self.goal.required_item not in object_ids:
                raise ValueError(
                    f"goal references unknown required item: {self.goal.required_item}"
                )
        if self.goal_expr is not None:
            self._validate_goal_expr_references(self.goal_expr, known_ids)

        return self

    @property
    def active_goal(self) -> GoalSpec | GoalExpr | None:
        """Return whichever goal form is currently active."""
        return self.goal if self.goal is not None else self.goal_expr

    def _validate_in_bounds(self, position: Position, label: str) -> None:
        x, y = position
        if not (0 <= x < self.width and 0 <= y < self.height):
            raise ValueError(f"{label} position {position} is out of bounds")

    def _validate_goal_expr_references(
        self,
        goal_expr: GoalExpr,
        known_ids: set[str],
    ) -> None:
        for reference in _collect_goal_expr_references(goal_expr):
            if reference not in known_ids:
                raise ValueError(f"goal_expr references unknown target: {reference}")


def _collect_goal_expr_references(goal_expr: GoalExpr) -> set[str]:
    references: set[str] = set()
    for key, value in goal_expr.args.items():
        if _goal_expr_arg_is_reference(key):
            references.update(_extract_string_references(value))
    for child in goal_expr.children:
        references.update(_collect_goal_expr_references(child))
    return references


def _goal_expr_arg_is_reference(key: str) -> bool:
    normalized_key = key.strip().lower()
    return any(
        token in normalized_key
        for token in (
            "object",
            "target",
            "required_item",
            "required",
            "door",
            "item",
            "source",
            "cue",
        )
    )


def _extract_string_references(value: object) -> set[str]:
    if isinstance(value, str):
        return {value}
    if isinstance(value, dict):
        references: set[str] = set()
        for nested_value in value.values():
            references.update(_extract_string_references(nested_value))
        return references
    if isinstance(value, (list, tuple, set)):
        references: set[str] = set()
        for item in value:
            references.update(_extract_string_references(item))
        return references
    return set()


GoalExpr.model_rebuild()


def goal_payload(goal: GoalSpec | GoalExpr | None) -> dict[str, object]:
    """Return a serializable payload for either goal representation."""
    if goal is None:
        return {}
    return goal.model_dump()


def goal_label(goal: GoalSpec | GoalExpr | None, mission: str | None = None) -> str:
    """Return a short human-readable label for the active goal."""
    if mission:
        return mission
    if goal is None:
        return "no goal"
    if isinstance(goal, GoalSpec):
        if goal.type == GoalType.GOTO_POSITION and goal.position is not None:
            return f"{goal.type} -> {goal.position}"
        if goal.required_item is not None:
            return f"{goal.type} -> {goal.required_item} to {goal.target}"
        if goal.target is not None:
            return f"{goal.type} -> {goal.target}"
        return str(goal.type)
    if goal.kind == "predicate":
        if goal.predicate is not None and goal.args:
            return f"{goal.predicate} {goal.args}"
        return goal.predicate or "predicate"
    return goal.kind


def goal_is_satisfied(world: Any, goal: GoalSpec | GoalExpr | None) -> bool:
    """Evaluate a goal or goal expression against the current world state."""
    if goal is None:
        return False
    if isinstance(goal, GoalSpec):
        return _goal_spec_satisfied(world, goal)
    return _goal_expr_satisfied(world, goal)


def _goal_spec_satisfied(world: Any, goal: GoalSpec) -> bool:
    if goal.type == GoalType.PICKUP:
        return goal.target in getattr(world, "inventory", []) or any(
            event == f"picked_up:{goal.target}" for event in getattr(world, "event_log", [])
        )

    if goal.type == GoalType.GOTO_OBJECT:
        target = getattr(world, "objects", {}).get(goal.target or "")
        return target is not None and _is_adjacent_or_same(
            getattr(world, "agent_position", (0, 0)),
            target.position,
        )

    if goal.type == GoalType.GOTO_POSITION:
        return goal.position == getattr(world, "agent_position", None)

    if goal.type == GoalType.UNLOCK_DOOR:
        door = getattr(world, "doors", {}).get(goal.target or "")
        return door is not None and not door.locked

    if goal.type == GoalType.REACH_GOAL:
        target = getattr(world, "objects", {}).get(goal.target or "")
        return target is not None and target.position == getattr(world, "agent_position", None)

    if goal.type == GoalType.PLACE_OBJECT:
        objects = getattr(world, "objects", {})
        item = objects.get(goal.required_item or "")
        target = objects.get(goal.target or "")
        return (
            item is not None
            and target is not None
            and (item.position == target.position or item.on == target.id)
        )

    return False


def _goal_expr_satisfied(world: Any, goal_expr: GoalExpr) -> bool:
    if goal_expr.kind == "predicate":
        return _goal_predicate_satisfied(world, goal_expr.predicate or "", goal_expr.args)

    if goal_expr.kind == "not":
        return not _goal_expr_satisfied(world, goal_expr.children[0])

    if goal_expr.kind in {"and", "sequence"}:
        return all(_goal_expr_satisfied(world, child) for child in goal_expr.children)

    if goal_expr.kind == "or":
        return any(_goal_expr_satisfied(world, child) for child in goal_expr.children)

    return False


def _goal_predicate_satisfied(world: Any, predicate: str, args: dict[str, object]) -> bool:
    normalized = predicate.strip().lower()
    agent_position = getattr(world, "agent_position", None)
    inventory = set(getattr(world, "inventory", []))
    objects = getattr(world, "objects", {})
    doors = getattr(world, "doors", {})

    if normalized in {"has", "picked_up"}:
        object_id = _first_reference_value(args, "object", "target", "item", "required_item", "cue")
        return object_id is not None and (
            object_id in inventory
            or any(event == f"picked_up:{object_id}" for event in getattr(world, "event_log", []))
        )

    if normalized in {"open", "unlocked"}:
        door_id = _first_reference_value(args, "object", "target", "door")
        door = doors.get(door_id or "")
        if door is None:
            return False
        if normalized == "open":
            return bool(getattr(door, "open", False))
        return not bool(getattr(door, "locked", False))

    if normalized in {"reached", "at"}:
        reference = _first_reference_value(args, "object", "target", "item", "door")
        if reference is None and "position" in args:
            position = _coerce_position(args.get("position"))
            return position == agent_position if position is not None else False
        target = objects.get(reference or "") or doors.get(reference or "")
        if target is None or agent_position is None:
            return False
        target_position = getattr(target, "position", None)
        return target_position is not None and _is_adjacent_or_same(agent_position, target_position)

    if normalized == "adjacent":
        reference = _first_reference_value(args, "object", "target", "item", "door")
        if reference is None and "position" in args:
            position = _coerce_position(args.get("position"))
            return (
                position is not None
                and agent_position is not None
                and _is_adjacent(
                    agent_position,
                    position,
                )
            )
        target = objects.get(reference or "") or doors.get(reference or "")
        if target is None or agent_position is None:
            return False
        target_position = getattr(target, "position", None)
        return target_position is not None and _is_adjacent(agent_position, target_position)

    if normalized == "object_near":
        object_id = _first_reference_value(args, "object", "source", "item", "cue")
        target_id = _first_reference_value(args, "target", "door", "cue")
        if object_id is None or target_id is None:
            return False
        source = objects.get(object_id)
        target = objects.get(target_id) or doors.get(target_id)
        if source is None or target is None:
            return False
        return _positions_near(getattr(source, "position", None), getattr(target, "position", None))

    if normalized == "object_on":
        object_id = _first_reference_value(args, "object", "source", "item", "cue")
        target_id = _first_reference_value(args, "target", "door", "cue")
        if object_id is None or target_id is None:
            return False
        source = objects.get(object_id)
        target = objects.get(target_id) or doors.get(target_id)
        if source is None or target is None:
            return False
        return getattr(source, "on", None) == target_id or getattr(
            source, "position", None
        ) == getattr(
            target,
            "position",
            None,
        )

    if normalized == "avoid":
        references = _collect_referenced_positions(world, args)
        if agent_position is None:
            return False
        return agent_position not in references

    return False


def _collect_referenced_positions(world: Any, args: dict[str, object]) -> set[Position]:
    positions: set[Position] = set()
    objects = getattr(world, "objects", {})
    doors = getattr(world, "doors", {})
    for reference in _extract_reference_values(args):
        target = objects.get(reference) or doors.get(reference)
        if target is not None and getattr(target, "position", None) is not None:
            positions.add(getattr(target, "position"))
    if "position" in args:
        position = _coerce_position(args.get("position"))
        if position is not None:
            positions.add(position)
    return positions


def _first_reference_value(args: dict[str, object], *keys: str) -> str | None:
    for key in keys:
        value = args.get(key)
        if isinstance(value, str):
            return value
    return None


def _extract_reference_values(value: object) -> set[str]:
    if isinstance(value, str):
        return {value}
    if isinstance(value, dict):
        references: set[str] = set()
        for nested_value in value.values():
            references.update(_extract_reference_values(nested_value))
        return references
    if isinstance(value, (list, tuple, set)):
        references: set[str] = set()
        for item in value:
            references.update(_extract_reference_values(item))
        return references
    return set()


def _coerce_position(value: object | None) -> Position | None:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        x, y = value
        if isinstance(x, int) and isinstance(y, int):
            return (x, y)
    return None


def _positions_near(first: Position | None, second: Position | None) -> bool:
    if first is None or second is None:
        return False
    return abs(first[0] - second[0]) + abs(first[1] - second[1]) <= 1


def _is_adjacent(first: Position, second: Position) -> bool:
    return abs(first[0] - second[0]) + abs(first[1] - second[1]) == 1


def _is_adjacent_or_same(first: Position, second: Position) -> bool:
    return abs(first[0] - second[0]) + abs(first[1] - second[1]) <= 1

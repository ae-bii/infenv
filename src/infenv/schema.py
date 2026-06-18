"""Pydantic models for infenv scene specifications."""

from __future__ import annotations

from enum import StrEnum
from typing import TypeAlias

from pydantic import BaseModel, ConfigDict, Field, model_validator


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
    TABLE = "table"
    CAN = "can"
    BOX = "box"
    GOAL = "goal"
    SWITCH = "switch"


class GoalType(StrEnum):
    """Supported objective types."""

    GOTO_OBJECT = "goto_object"
    GOTO_POSITION = "goto_position"
    PICKUP = "pickup"
    UNLOCK_DOOR = "unlock_door"
    PLACE_OBJECT = "place_object"
    REACH_GOAL = "reach_goal"


VALID_COLORS = tuple(color.value for color in Color)
VALID_ENTITY_TYPES = tuple(entity_type.value for entity_type in EntityType)
VALID_GOAL_TYPES = tuple(goal_type.value for goal_type in GoalType)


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
    color: Color | None = None
    locked: bool = False
    connects: tuple[str, str]

    @model_validator(mode="after")
    def validate_connects(self) -> "DoorSpec":
        if self.connects[0] == self.connects[1]:
            raise ValueError("door must connect two distinct rooms")
        return self


class ObjectSpec(InfEnvModel):
    """Interactive or structural object in the world."""

    id: str
    type: EntityType
    position: Position
    color: Color | None = None
    on: str | None = None
    pickup: bool = False


class AgentSpec(InfEnvModel):
    """Agent spawn and inventory state."""

    position: Position
    inventory: list[str] = Field(default_factory=list)


class GoalSpec(InfEnvModel):
    """Scene objective definition."""

    type: GoalType
    target: str | None = None
    position: Position | None = None
    required_item: str | None = None

    @model_validator(mode="after")
    def validate_goal_shape(self) -> "GoalSpec":
        if self.type == GoalType.GOTO_POSITION and self.position is None:
            raise ValueError("goto_position goal requires a position")
        if self.type != GoalType.GOTO_POSITION and self.target is None:
            raise ValueError(f"{self.type} goal requires a target")
        if self.type == GoalType.PLACE_OBJECT and self.required_item is None:
            raise ValueError("place_object goal requires required_item")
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
    goal: GoalSpec

    @model_validator(mode="after")
    def validate_references(self) -> "SceneSpec":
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

        self._validate_in_bounds(self.agent.position, "agent")

        for item_id in self.agent.inventory:
            if item_id not in object_ids:
                raise ValueError(f"agent inventory references unknown object: {item_id}")

        if self.goal.position is not None:
            self._validate_in_bounds(self.goal.position, "goal position")
        if self.goal.target is not None and self.goal.target not in known_ids:
            raise ValueError(f"goal references unknown target: {self.goal.target}")
        if self.goal.required_item is not None and self.goal.required_item not in object_ids:
            raise ValueError(f"goal references unknown required item: {self.goal.required_item}")

        return self

    def _validate_in_bounds(self, position: Position, label: str) -> None:
        x, y = position
        if not (0 <= x < self.width and 0 <= y < self.height):
            raise ValueError(f"{label} position {position} is out of bounds")

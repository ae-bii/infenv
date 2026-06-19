"""Template registry for InfEnv environment templates."""

from __future__ import annotations

from dataclasses import dataclass

from infenv.templates import BlockedUnlockPickupTemplate
from infenv.templates import CrossingTemplate
from infenv.templates import DoorKeyTemplate
from infenv.templates import DynamicObstaclesTemplate
from infenv.templates import EmptyTemplate
from infenv.templates import EnvironmentTemplate
from infenv.templates import FetchTemplate
from infenv.templates import FourRoomsTemplate
from infenv.templates import GoToDoorTemplate
from infenv.templates import GoToObjectTemplate
from infenv.templates import KeyCorridorTemplate
from infenv.templates import LavaGapTemplate
from infenv.templates import LockedRoomTemplate
from infenv.templates import MemoryTemplate
from infenv.templates import MultiRoomTemplate
from infenv.templates import PlaygroundTemplate
from infenv.templates import PutNearTemplate
from infenv.templates import RedBlueDoorTemplate
from infenv.templates import UnlockPickupTemplate
from infenv.templates import UnlockTemplate


@dataclass(frozen=True, slots=True)
class TemplateDef:
    """Compatibility metadata for a named environment template."""

    name: str
    description: str = ""


TEMPLATE_REGISTRY: dict[str, EnvironmentTemplate] = {
    "empty": EmptyTemplate(),
    "door_key": DoorKeyTemplate(),
    "unlock": UnlockTemplate(),
    "unlock_pickup": UnlockPickupTemplate(),
    "blocked_unlock_pickup": BlockedUnlockPickupTemplate(),
    "key_corridor": KeyCorridorTemplate(),
    "locked_room": LockedRoomTemplate(),
    "four_rooms": FourRoomsTemplate(),
    "multi_room": MultiRoomTemplate(),
    "goto_object": GoToObjectTemplate(),
    "goto_door": GoToDoorTemplate(),
    "fetch": FetchTemplate(),
    "put_near": PutNearTemplate(),
    "red_blue_door": RedBlueDoorTemplate(),
    "lava_gap": LavaGapTemplate(),
    "crossing": CrossingTemplate(),
    "dynamic_obstacles": DynamicObstaclesTemplate(),
    "memory": MemoryTemplate(),
    "playground": PlaygroundTemplate(),
}

TEMPLATE_NAMES: tuple[str, ...] = tuple(TEMPLATE_REGISTRY)


def get_template(name: str) -> EnvironmentTemplate | None:
    """Return the registered template instance, if present."""
    return TEMPLATE_REGISTRY.get(name)


def list_templates() -> tuple[str, ...]:
    """Return the registry order as a stable tuple of template names."""
    return TEMPLATE_NAMES

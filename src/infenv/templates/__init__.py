"""Environment template classes for InfEnv."""

from infenv.templates.base import EnvironmentTemplate
from infenv.templates.base import NamedTemplate
from infenv.templates.base import TemplateBase
from infenv.templates.base import TemplateParams
from infenv.templates.blocked_unlock_pickup import BlockedUnlockPickupTemplate
from infenv.templates.crossing import CrossingTemplate
from infenv.templates.door_key import DoorKeyTemplate
from infenv.templates.dynamic_obstacles import DynamicObstaclesTemplate
from infenv.templates.empty import EmptyTemplate
from infenv.templates.fetch import FetchTemplate
from infenv.templates.four_rooms import FourRoomsTemplate
from infenv.templates.goto_door import GoToDoorTemplate
from infenv.templates.goto_object import GoToObjectTemplate
from infenv.templates.key_corridor import KeyCorridorTemplate
from infenv.templates.lava_gap import LavaGapTemplate
from infenv.templates.locked_room import LockedRoomTemplate
from infenv.templates.memory import MemoryTemplate
from infenv.templates.multi_room import MultiRoomTemplate
from infenv.templates.playground import PlaygroundTemplate
from infenv.templates.put_near import PutNearTemplate
from infenv.templates.red_blue_door import RedBlueDoorTemplate
from infenv.templates.unlock import UnlockTemplate
from infenv.templates.unlock_pickup import UnlockPickupTemplate


def _engine_module():
    from infenv.templates import engine as engine_module

    return engine_module


def generate_template_scene(*args, **kwargs):
    return _engine_module().generate_template_scene(*args, **kwargs)


def __getattr__(name: str):
    if name in {"SUPPORTED_TEMPLATE_NAMES", "WAVE1_TEMPLATE_NAMES"}:
        return getattr(_engine_module(), name)
    raise AttributeError(name)


__all__ = [
    "BlockedUnlockPickupTemplate",
    "CrossingTemplate",
    "DoorKeyTemplate",
    "DynamicObstaclesTemplate",
    "EmptyTemplate",
    "EnvironmentTemplate",
    "FetchTemplate",
    "FourRoomsTemplate",
    "GoToDoorTemplate",
    "GoToObjectTemplate",
    "KeyCorridorTemplate",
    "LavaGapTemplate",
    "LockedRoomTemplate",
    "MemoryTemplate",
    "MultiRoomTemplate",
    "NamedTemplate",
    "PlaygroundTemplate",
    "PutNearTemplate",
    "RedBlueDoorTemplate",
    "SUPPORTED_TEMPLATE_NAMES",
    "TemplateBase",
    "TemplateParams",
    "WAVE1_TEMPLATE_NAMES",
    "generate_template_scene",
    "UnlockPickupTemplate",
    "UnlockTemplate",
]

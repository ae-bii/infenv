"""Catalog of supported MiniGrid templates and environment IDs."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TemplateInfo:
    """Metadata about a template in the MiniGrid catalog."""

    name: str
    description: str
    env_ids: tuple[str, ...]


TEMPLATE_CATALOG: dict[str, TemplateInfo] = {
    "custom": TemplateInfo(
        "custom",
        "Custom MiniGrid scene synthesized from a structured scene spec.",
        (),
    ),
    "empty": TemplateInfo(
        "empty",
        "Empty room with a goal.",
        (
            "MiniGrid-Empty-5x5-v0",
            "MiniGrid-Empty-6x6-v0",
            "MiniGrid-Empty-8x8-v0",
            "MiniGrid-Empty-16x16-v0",
        ),
    ),
    "door_key": TemplateInfo(
        "door_key",
        "Locked door, matching key, goal behind door.",
        (
            "MiniGrid-DoorKey-5x5-v0",
            "MiniGrid-DoorKey-6x6-v0",
            "MiniGrid-DoorKey-8x8-v0",
            "MiniGrid-DoorKey-16x16-v0",
        ),
    ),
    "unlock": TemplateInfo("unlock", "Unlock a door.", ("MiniGrid-Unlock-v0",)),
    "unlock_pickup": TemplateInfo(
        "unlock_pickup",
        "Unlock a door and pick up target object.",
        ("MiniGrid-UnlockPickup-v0",),
    ),
    "blocked_unlock_pickup": TemplateInfo(
        "blocked_unlock_pickup",
        "Unblock, unlock, and pick up target.",
        ("MiniGrid-BlockedUnlockPickup-v0",),
    ),
    "key_corridor": TemplateInfo(
        "key_corridor",
        "Find key in corridor layout.",
        (
            "MiniGrid-KeyCorridorS3R1-v0",
            "MiniGrid-KeyCorridorS3R2-v0",
            "MiniGrid-KeyCorridorS3R3-v0",
            "MiniGrid-KeyCorridorS4R3-v0",
            "MiniGrid-KeyCorridorS5R3-v0",
        ),
    ),
    "locked_room": TemplateInfo(
        "locked_room",
        "Locked room task.",
        ("MiniGrid-LockedRoom-v0",),
    ),
    "four_rooms": TemplateInfo(
        "four_rooms",
        "Four connected rooms.",
        ("MiniGrid-FourRooms-v0",),
    ),
    "multi_room": TemplateInfo(
        "multi_room",
        "Chain of connected rooms.",
        (
            "MiniGrid-MultiRoom-N2-S4-v0",
            "MiniGrid-MultiRoom-N4-S5-v0",
            "MiniGrid-MultiRoom-N6-v0",
        ),
    ),
    "goto_object": TemplateInfo(
        "goto_object",
        "Go to a specified object.",
        ("MiniGrid-GoToObject-6x6-N2-v0", "MiniGrid-GoToObject-8x8-N2-v0"),
    ),
    "goto_door": TemplateInfo(
        "goto_door",
        "Go to a specified door.",
        ("MiniGrid-GoToDoor-8x8-v0",),
    ),
    "fetch": TemplateInfo(
        "fetch",
        "Pick up target object among distractors.",
        ("MiniGrid-Fetch-5x5-N2-v0", "MiniGrid-Fetch-6x6-N2-v0", "MiniGrid-Fetch-8x8-N3-v0"),
    ),
    "put_near": TemplateInfo(
        "put_near",
        "Put one object near another.",
        ("MiniGrid-PutNear-6x6-N2-v0", "MiniGrid-PutNear-8x8-N3-v0"),
    ),
    "red_blue_door": TemplateInfo(
        "red_blue_door",
        "Open red and blue doors in order.",
        ("MiniGrid-RedBlueDoors-6x6-v0", "MiniGrid-RedBlueDoors-8x8-v0"),
    ),
    "lava_gap": TemplateInfo(
        "lava_gap",
        "Cross through a safe lava gap.",
        ("MiniGrid-LavaGapS5-v0", "MiniGrid-LavaGapS6-v0", "MiniGrid-LavaGapS7-v0"),
    ),
    "crossing": TemplateInfo(
        "crossing",
        "Cross lava or wall barriers.",
        (
            "MiniGrid-LavaCrossingS9N1-v0",
            "MiniGrid-LavaCrossingS9N2-v0",
            "MiniGrid-LavaCrossingS11N5-v0",
            "MiniGrid-SimpleCrossingS9N1-v0",
            "MiniGrid-SimpleCrossingS11N5-v0",
        ),
    ),
    "dynamic_obstacles": TemplateInfo(
        "dynamic_obstacles",
        "Avoid moving obstacles.",
        (
            "MiniGrid-Dynamic-Obstacles-5x5-v0",
            "MiniGrid-Dynamic-Obstacles-6x6-v0",
            "MiniGrid-Dynamic-Obstacles-8x8-v0",
            "MiniGrid-Dynamic-Obstacles-16x16-v0",
        ),
    ),
    "memory": TemplateInfo(
        "memory",
        "Remember cue and choose matching target.",
        ("MiniGrid-MemoryS7-v0", "MiniGrid-MemoryS11-v0", "MiniGrid-MemoryS13-v0"),
    ),
    "playground": TemplateInfo(
        "playground",
        "Open-ended object interaction playground.",
        ("MiniGrid-Playground-v0",),
    ),
}

TEMPLATE_ALIASES: dict[str, tuple[str, ...]] = {
    "door_key": ("doorkey", "door key", "door-key"),
    "unlock": ("unlockdoor", "unlock door"),
    "unlock_pickup": ("unlockpickup", "unlock pickup", "unlock-pickup"),
    "blocked_unlock_pickup": (
        "blockedunlockpickup",
        "blocked unlock pickup",
        "blocked-unlock-pickup",
    ),
    "key_corridor": ("keycorridor", "key corridor"),
    "locked_room": ("lockedroom", "locked room"),
    "four_rooms": ("fourrooms", "four rooms", "four-room", "four room"),
    "multi_room": ("multiroom", "multi room", "many rooms"),
    "goto_object": (
        "gotoobject",
        "go to object",
        "goto object",
        "approach object",
        "reach object",
    ),
    "goto_door": ("gotodoor", "go to door", "goto door", "approach the door", "reach the door"),
    "fetch": (
        "fetch",
        "pickupobj",
        "pickupobject",
        "pickup object",
        "pick up object",
        "pick up the correct one",
        "pick up the correct object",
        "choose the correct one",
        "choose the correct object",
        "choose the correct item",
        "select the correct object",
        "multiple objects",
        "requested object",
        "requested item",
        "target object",
        "target item",
    ),
    "put_near": ("putnear", "put near"),
    "red_blue_door": ("redbluedoors", "red blue door", "red blue doors", "red-blue-door"),
    "lava_gap": ("lavagap", "lava gap"),
    "crossing": ("crossing", "lava crossing", "lava-crossing", "lavatraversing", "lava traversing"),
    "dynamic_obstacles": (
        "dynamicobstacles",
        "dynamic obstacle",
        "dynamic obstacles",
        "moving obstacle",
        "moving obstacles",
        "moving hazards",
        "maze with moving hazards",
    ),
    "memory": ("memory",),
    "playground": ("playground",),
}


def list_templates() -> list[str]:
    """Return the sorted template names."""

    return sorted(TEMPLATE_CATALOG)


def list_env_ids() -> list[str]:
    """Return the sorted unique MiniGrid environment IDs in the catalog."""

    env_ids: list[str] = []
    for info in TEMPLATE_CATALOG.values():
        env_ids.extend(info.env_ids)
    return sorted(set(env_ids))


def get_template(name: str) -> TemplateInfo:
    """Look up a template by name."""

    canonical_name = normalize_template_name(name)
    if canonical_name not in TEMPLATE_CATALOG:
        raise ValueError(f"unknown template: {name}")
    return TEMPLATE_CATALOG[canonical_name]


def normalize_template_name(name: str) -> str:
    """Return the canonical catalog key for a template alias."""

    normalized = _normalize_template_token(name)
    if normalized in _NORMALIZED_TEMPLATE_INDEX:
        return _NORMALIZED_TEMPLATE_INDEX[normalized]
    raise ValueError(f"unknown template: {name}")


def _normalize_template_token(value: str) -> str:
    return "".join(ch.lower() for ch in value if ch.isalnum())


def _build_normalized_template_index() -> dict[str, str]:
    index: dict[str, str] = {}
    for name, info in TEMPLATE_CATALOG.items():
        index[_normalize_template_token(name)] = name
        for env_id in info.env_ids:
            index[_normalize_template_token(env_id)] = name
            if env_id.lower().startswith("minigrid-"):
                index[_normalize_template_token(env_id[len("MiniGrid-") :])] = name
        for alias in TEMPLATE_ALIASES.get(name, ()):
            index[_normalize_template_token(alias)] = name
    return index


_NORMALIZED_TEMPLATE_INDEX = _build_normalized_template_index()

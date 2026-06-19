"""Observation builders for policy attachment."""

from __future__ import annotations

from typing import Any

import numpy as np

from infenv.registry.objects import get_object_def
from infenv.renderer import render_frame
from infenv.schema import EntityType, SceneSpec
from infenv.schema import goal_label
from infenv.schema import goal_payload
from infenv.world import World


GRID_CHANNELS = (
    "blocked",
    "floor",
    "agent",
    "door_open",
    "door_locked",
    "door_closed",
    "key",
    "pickup_object",
    "table",
    "goal",
    "lava",
    "water",
    "bridge",
    "moving_obstacle",
    "distractor",
    "box_open",
    "box_closed",
)


def make_observation(
    world: World,
    scene_spec: SceneSpec,
    obs_mode: str,
    obs_radius: int = 5,
):
    """Construct an observation in the requested mode."""
    if obs_mode == "symbolic":
        return _symbolic_observation(world, scene_spec)
    if obs_mode == "local_symbolic":
        return _local_symbolic_observation(world, scene_spec, obs_radius)
    if obs_mode == "grid":
        return _grid_observation(world)
    if obs_mode == "rgb":
        return render_frame(world, prompt=scene_spec.name)
    if obs_mode == "multimodal":
        return {
            "goal_text": _goal_text(scene_spec),
            "symbolic": _local_symbolic_observation(world, scene_spec, obs_radius),
            "rgb": render_frame(world, prompt=scene_spec.name),
        }
    msg = f"unsupported observation mode: {obs_mode}"
    raise ValueError(msg)


def _symbolic_observation(world: World, scene_spec: SceneSpec) -> dict[str, Any]:
    active_goal = scene_spec.active_goal
    return {
        "agent": {
            "position": list(world.agent_position),
            "inventory": list(world.inventory),
        },
        "doors": [
            {
                "id": door.id,
                "position": list(door.position),
                "locked": door.locked,
                "open": door.open,
                "color": door.color,
            }
            for door in world.doors.values()
        ],
        "objects": [
            {
                "id": obj.id,
                "type": str(obj.type),
                "position": list(obj.position),
                "color": obj.color,
                "pickup": obj.pickup,
                "carried": obj.carried,
                "on": obj.on,
                "contains": obj.contains,
                "hidden": obj.hidden,
                "state": dict(obj.state),
            }
            for obj in world.objects.values()
            if not obj.carried and not obj.hidden
        ],
        "goal": goal_payload(active_goal),
        "step_count": world.step_count,
        "events": list(world.event_log),
        "failed": world.failed,
        "failure_reason": world.failure_reason,
    }


def _local_symbolic_observation(
    world: World,
    scene_spec: SceneSpec,
    obs_radius: int,
) -> dict[str, Any]:
    symbolic = _symbolic_observation(world, scene_spec)
    agent_x, agent_y = world.agent_position

    symbolic["doors"] = [
        door
        for door in symbolic["doors"]
        if _within_radius((agent_x, agent_y), tuple(door["position"]), obs_radius)
    ]
    symbolic["objects"] = [
        obj
        for obj in symbolic["objects"]
        if _within_radius((agent_x, agent_y), tuple(obj["position"]), obs_radius)
    ]
    symbolic["obs_radius"] = obs_radius
    return symbolic


def _grid_observation(world: World) -> np.ndarray:
    channel_index = {name: idx for idx, name in enumerate(GRID_CHANNELS)}
    grid = np.zeros((world.spec.height, world.spec.width, len(GRID_CHANNELS)), dtype=np.uint8)

    for x, y in world.base_walkable_positions:
        grid[y, x, channel_index["floor"]] = 1

    for obj in world.objects.values():
        if obj.carried or obj.hidden:
            continue
        x, y = obj.position
        obj_def = get_object_def(obj.type)
        box_open = obj.type == EntityType.BOX and bool(obj.state.get("open", False))
        if obj.type == EntityType.KEY:
            grid[y, x, channel_index["key"]] = 1
        elif obj.type == EntityType.BOX:
            grid[y, x, channel_index["pickup_object"]] = 1
            if box_open:
                grid[y, x, channel_index["box_open"]] = 1
            else:
                grid[y, x, channel_index["box_closed"]] = 1
        elif obj.type == EntityType.CAN:
            grid[y, x, channel_index["pickup_object"]] = 1
        elif obj.type == EntityType.LAVA:
            grid[y, x, channel_index["lava"]] = 1
        elif obj.type == EntityType.WATER:
            grid[y, x, channel_index["water"]] = 1
        elif obj.type == EntityType.BRIDGE:
            grid[y, x, channel_index["bridge"]] = 1
        elif obj.type == EntityType.MOVING_OBSTACLE:
            grid[y, x, channel_index["moving_obstacle"]] = 1
        elif obj.type == EntityType.DISTRACTOR:
            grid[y, x, channel_index["distractor"]] = 1
        elif obj.type == EntityType.TABLE:
            grid[y, x, channel_index["table"]] = 1
        elif obj.type == EntityType.GOAL:
            grid[y, x, channel_index["goal"]] = 1
        elif obj_def is not None and obj_def.pickupable:
            grid[y, x, channel_index["pickup_object"]] = 1
        if (
            obj.type in {EntityType.WALL, EntityType.TABLE, EntityType.MOVING_OBSTACLE}
            or (obj.type == EntityType.BOX and not box_open)
            or (not box_open and bool(obj.state.get("blocking", False)))
            or (obj_def is not None and obj_def.blocks_movement and not box_open)
        ):
            grid[y, x, channel_index["blocked"]] = 1

    for door in world.doors.values():
        x, y = door.position
        if door.locked:
            grid[y, x, channel_index["door_locked"]] = 1
            grid[y, x, channel_index["blocked"]] = 1
        elif door.open:
            grid[y, x, channel_index["door_open"]] = 1
        else:
            grid[y, x, channel_index["door_closed"]] = 1
            grid[y, x, channel_index["blocked"]] = 1

    for y in range(world.spec.height):
        for x in range(world.spec.width):
            if (x, y) not in world.base_walkable_positions:
                grid[y, x, channel_index["blocked"]] = 1

    ax, ay = world.agent_position
    grid[ay, ax, channel_index["agent"]] = 1
    return grid


def _goal_text(scene_spec: SceneSpec) -> str:
    return goal_label(scene_spec.active_goal, scene_spec.mission)


def _within_radius(first: tuple[int, int], second: tuple[int, int], radius: int) -> bool:
    return abs(first[0] - second[0]) + abs(first[1] - second[1]) <= radius

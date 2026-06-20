"""Procedural scene generation."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from random import Random

import pygame

from infenv.registry.objects import get_object_def
from infenv.parser import GoalRequest, LocationHint, SceneRequest
from infenv.schema import (
    AgentSpec,
    Color,
    DoorSpec,
    EntityType,
    GoalSpec,
    GoalType,
    ObjectSpec,
    RoomSpec,
    SceneSpec,
)


Position = tuple[int, int]
RoomPlacement = dict[str, list[Position]]
OUTPUT_DIR = Path("outputs/latest")
TILE_SIZE = 20


def generate_scene(request: SceneRequest) -> SceneSpec:
    """Generate a concrete scene specification from a parsed request."""
    if request.family == "maze":
        return _generate_maze_scene(request)
    if request.family == "warehouse" and request.num_rooms == 1:
        return _generate_open_warehouse_scene(request)
    return _generate_room_graph_scene(request)


def write_scene_artifacts(spec: SceneSpec, output_dir: Path = OUTPUT_DIR) -> tuple[Path, Path]:
    """Write a generated scene spec and a simple preview image."""
    output_dir.mkdir(parents=True, exist_ok=True)
    spec_path = output_dir / "spec.json"
    preview_path = output_dir / "preview.png"

    spec_path.write_text(spec.model_dump_json(indent=2) + "\n", encoding="utf-8")
    _render_preview(spec, preview_path)
    return spec_path, preview_path


def _generate_room_graph_scene(request: SceneRequest) -> SceneSpec:
    rng = Random(request.seed)
    rooms = _make_graph_rooms(request.width, request.height, request.num_rooms)
    room_by_id = {room.id: room for room in rooms}
    progression = _room_progression(rooms)
    adjacency = list(zip(progression, progression[1:]))
    doors = _make_graph_doors(request.locked_doors, adjacency)

    occupancy = _room_floor_positions(rooms)
    agent_position = _pop_position(
        occupancy[progression[0].id], room_by_id[progression[0].id], rng, preferred="left"
    )

    object_specs = _materialize_objects(request, progression, occupancy, room_by_id, rng, doors)
    goal_spec = _materialize_goal(request.goal, object_specs, doors)

    return SceneSpec(
        name=_scene_name(request),
        seed=request.seed,
        width=request.width,
        height=request.height,
        theme=request.theme,
        rooms=rooms,
        doors=doors,
        objects=object_specs,
        agent=AgentSpec(position=agent_position, inventory=[]),
        goal=goal_spec,
    )


def _generate_open_warehouse_scene(request: SceneRequest) -> SceneSpec:
    rng = Random(request.seed)
    room = RoomSpec(id="warehouse", rect=(1, 1, request.width - 2, request.height - 2))
    occupancy = _room_floor_positions([room])
    room_by_id = {room.id: room}
    agent_position = _pop_position(occupancy[room.id], room, rng, preferred="left")

    object_specs = _materialize_objects(request, [room], occupancy, room_by_id, rng)
    if not any(obj.type == EntityType.TABLE for obj in object_specs):
        table_position = _pop_position(occupancy[room.id], room, rng, preferred="center")
        object_specs.append(
            ObjectSpec(id="table_1", type=EntityType.TABLE.value, position=table_position)
        )
    if not any(obj.type == EntityType.GOAL for obj in object_specs) and request.goal.type in {
        GoalType.PLACE_OBJECT,
        GoalType.REACH_GOAL,
    }:
        goal_position = _pop_position(occupancy[room.id], room, rng, preferred="right")
        object_specs.append(
            ObjectSpec(id="goal_1", type=EntityType.GOAL.value, position=goal_position)
        )

    object_specs.extend(_warehouse_obstacles(occupancy[room.id], room, rng))
    goal_spec = _materialize_goal(request.goal, object_specs, [])

    return SceneSpec(
        name=_scene_name(request),
        seed=request.seed,
        width=request.width,
        height=request.height,
        theme=request.theme,
        rooms=[room],
        doors=[],
        objects=object_specs,
        agent=AgentSpec(position=agent_position, inventory=[]),
        goal=goal_spec,
    )


def _generate_maze_scene(request: SceneRequest) -> SceneSpec:
    rng = Random(request.seed)
    width = request.width if request.width % 2 == 0 else request.width - 1
    height = request.height if request.height % 2 == 0 else request.height - 1
    width = max(width, 12)
    height = max(height, 12)

    open_cells = _carve_maze(width, height, rng)
    start = (1, 1)
    goal_cell = (width - 3, height - 3)
    path = _shortest_path(start, goal_cell, open_cells)
    if not path:
        raise ValueError("maze generation failed to produce a traversable path")

    door_requests = request.locked_doors or []
    door_specs: list[DoorSpec] = []
    blocked_cells: set[Position] = set()
    door_positions = _maze_door_positions(path, len(door_requests))
    for index, (door_request, door_position) in enumerate(
        zip(door_requests, door_positions), start=1
    ):
        blocked_cells.add(door_position)
        door_specs.append(
            DoorSpec(
                id=_door_id(index, door_request.color),
                position=door_position,
                color=door_request.color,
                locked=door_request.locked,
                connects=("maze_start", "maze_goal"),
            )
        )

    wall_objects: list[ObjectSpec] = []
    wall_index = 1
    for y in range(height):
        for x in range(width):
            if (x, y) in open_cells or (x, y) in blocked_cells:
                continue
            wall_objects.append(
                ObjectSpec(id=f"wall_{wall_index}", type=EntityType.WALL.value, position=(x, y))
            )
            wall_index += 1

    rooms = [
        RoomSpec(id="maze_start", rect=(1, 1, max(2, width // 2 - 1), height - 2)),
        RoomSpec(id="maze_goal", rect=(width // 2, 1, width - width // 2 - 1, height - 2)),
    ]
    occupancy = {"maze_start": [], "maze_goal": []}
    for cell in open_cells:
        if cell in blocked_cells:
            continue
        if cell[0] < width // 2:
            occupancy["maze_start"].append(cell)
        else:
            occupancy["maze_goal"].append(cell)

    object_specs = _materialize_maze_objects(request, occupancy, rooms, rng, path, door_specs)
    object_specs.extend(wall_objects)
    goal_spec = _materialize_goal(request.goal, object_specs, door_specs)

    return SceneSpec(
        name=_scene_name(request),
        seed=request.seed,
        width=width,
        height=height,
        theme=request.theme,
        rooms=rooms,
        doors=door_specs,
        objects=object_specs,
        agent=AgentSpec(position=start, inventory=[]),
        goal=goal_spec,
    )


def _make_graph_rooms(width: int, height: int, num_rooms: int) -> list[RoomSpec]:
    if num_rooms <= 3:
        room_width = max(6, (width - (num_rooms + 1)) // num_rooms)
        room_height = height - 2
        rooms = []
        x = 1
        for index in range(num_rooms):
            rooms.append(RoomSpec(id=f"room_{index + 1}", rect=(x, 1, room_width, room_height)))
            x += room_width - 1
        return rooms

    cols = 2
    rows = (num_rooms + 1) // 2
    room_width = max(6, (width - (cols + 1)) // cols)
    room_height = max(5, (height - (rows + 1)) // rows)
    rooms = []
    for index in range(num_rooms):
        row = index // cols
        col = index % cols
        x = 1 + col * (room_width - 1)
        y = 1 + row * (room_height - 1)
        rooms.append(RoomSpec(id=f"room_{index + 1}", rect=(x, y, room_width, room_height)))
    return rooms


def _make_graph_doors(
    door_requests: list,
    adjacency: list[tuple[RoomSpec, RoomSpec]],
) -> list[DoorSpec]:
    doors: list[DoorSpec] = []
    for index, (left, right) in enumerate(adjacency, start=1):
        req = door_requests[index - 1] if index - 1 < len(door_requests) else None
        position = _door_position_between(left, right)
        doors.append(
            DoorSpec(
                id=_door_id(index, req.color if req is not None else None),
                position=position,
                color=req.color if req is not None else None,
                locked=req.locked if req is not None else False,
                connects=(left.id, right.id),
            )
        )
    return doors


def _door_position_between(left: RoomSpec, right: RoomSpec) -> Position:
    left_x, left_y, left_w, left_h = left.rect
    right_x, right_y, right_w, right_h = right.rect

    left_right_edge = left_x + left_w - 1
    right_right_edge = right_x + right_w - 1
    left_bottom_edge = left_y + left_h - 1
    right_bottom_edge = right_y + right_h - 1

    if left_right_edge == right_x or right_right_edge == left_x:
        shared_x = right_x if left_right_edge == right_x else left_x
        overlap_top = max(left_y, right_y)
        overlap_bottom = min(left_bottom_edge, right_bottom_edge)
        shared_y = (overlap_top + overlap_bottom) // 2
        return (shared_x, shared_y)

    if left_bottom_edge == right_y or right_bottom_edge == left_y:
        shared_y = right_y if left_bottom_edge == right_y else left_y
        overlap_left = max(left_x, right_x)
        overlap_right = min(left_right_edge, right_right_edge)
        shared_x = (overlap_left + overlap_right) // 2
        return (shared_x, shared_y)

    raise ValueError(f"rooms {left.id} and {right.id} do not share a boundary")


def _room_floor_positions(rooms: list[RoomSpec]) -> RoomPlacement:
    placements: RoomPlacement = {}
    for room in rooms:
        x, y, width, height = room.rect
        positions = []
        for py in range(y + 1, y + height - 1):
            for px in range(x + 1, x + width - 1):
                positions.append((px, py))
        placements[room.id] = positions
    return placements


def _materialize_objects(
    request: SceneRequest,
    rooms: list[RoomSpec],
    occupancy: RoomPlacement,
    room_by_id: dict[str, RoomSpec],
    rng: Random,
    doors: list[DoorSpec] | None = None,
) -> list[ObjectSpec]:
    object_specs: list[ObjectSpec] = []
    counters: dict[str, int] = {}
    final_room = rooms[-1]
    key_rooms_by_color = _key_rooms_by_color(doors or [], room_by_id)

    for obj_request in request.objects:
        room = _select_room_for_object_request(
            obj_request,
            rooms,
            room_by_id,
            key_rooms_by_color,
            final_room,
        )
        if obj_request.type in {"can", "box", "goal"} and obj_request.location_hint in {
            LocationHint.ANY,
            "any",
        }:
            room = final_room

        support_id = None
        position = _pop_position(occupancy[room.id], room_by_id[room.id], rng)
        if obj_request.on == "table":
            support_id = _find_existing_id_in_room(
                object_specs,
                EntityType.TABLE,
                room_by_id[room.id],
            )
            if support_id is None:
                table_position = position
                table_id = _next_id("table", counters)
                object_specs.append(
                    ObjectSpec(id=table_id, type=EntityType.TABLE.value, position=table_position)
                )
                support_id = table_id
            position = _object_position_by_id(object_specs, support_id)

        object_specs.append(
            ObjectSpec(
                id=_next_id(obj_request.type, counters, obj_request.color),
                type=obj_request.type,
                position=position,
                color=obj_request.color,
                on=support_id,
                pickup=obj_request.pickup,
            )
        )

    if request.goal.type in {GoalType.REACH_GOAL, GoalType.PLACE_OBJECT} and not any(
        obj.type == EntityType.GOAL for obj in object_specs
    ):
        room = final_room
        position = _pop_position(occupancy[room.id], room_by_id[room.id], rng, preferred="right")
        object_specs.append(
            ObjectSpec(id=_next_id("goal", counters), type=EntityType.GOAL.value, position=position)
        )

    return object_specs


def _materialize_maze_objects(
    request: SceneRequest,
    occupancy: RoomPlacement,
    rooms: list[RoomSpec],
    rng: Random,
    path: list[Position],
    doors: list[DoorSpec],
) -> list[ObjectSpec]:
    object_specs: list[ObjectSpec] = []
    counters: dict[str, int] = {}
    final_path_cell = path[-1]
    avoid_positions = {final_path_cell}
    door_positions = [door.position for door in doors]
    door_indices = [path.index(position) for position in door_positions if position in path]
    key_positions_by_color = _maze_key_positions(path, doors)
    final_segment_start = (door_indices[-1] + 2) if door_indices else max(1, len(path) // 2)

    for obj_request in request.objects:
        if obj_request.type == "goal":
            position = final_path_cell
        elif obj_request.type == "key" and obj_request.color is not None:
            position = key_positions_by_color.get(
                str(obj_request.color), path[2] if len(path) > 3 else path[1]
            )
        elif obj_request.location_hint in {LocationHint.BEHIND_DOOR, "behind_door"}:
            position = path[min(len(path) - 1, max(final_segment_start, len(path) - 3))]
        elif obj_request.type in {"can", "box"} and obj_request.location_hint in {
            LocationHint.ANY,
            "any",
        }:
            position = _maze_target_position(
                path,
                occupancy,
                rooms,
                final_segment_start,
                avoid_positions=avoid_positions,
            )
        elif obj_request.type == "table" and obj_request.location_hint in {
            LocationHint.ANY,
            "any",
        }:
            position = _maze_table_position(
                path,
                occupancy,
                rooms,
                final_segment_start,
                avoid_positions=avoid_positions,
            )
        else:
            room = _select_room_for_hint(obj_request.location_hint, rooms)
            position = _pop_position(occupancy[room.id], room, rng)

        support_id = None
        if obj_request.on == "table":
            support_id = _find_existing_id(object_specs, EntityType.TABLE)
            if support_id is None:
                table_id = _next_id("table", counters)
                object_specs.append(
                    ObjectSpec(id=table_id, type=EntityType.TABLE.value, position=position)
                )
                support_id = table_id
            else:
                position = _object_position_by_id(object_specs, support_id)

        object_specs.append(
            ObjectSpec(
                id=_next_id(obj_request.type, counters, obj_request.color),
                type=obj_request.type,
                position=position,
                color=obj_request.color,
                on=support_id,
                pickup=obj_request.pickup,
            )
        )

    if request.goal.type in {GoalType.REACH_GOAL, GoalType.PLACE_OBJECT} and not any(
        obj.type == EntityType.GOAL for obj in object_specs
    ):
        object_specs.append(
            ObjectSpec(
                id=_next_id("goal", counters), type=EntityType.GOAL.value, position=final_path_cell
            )
        )

    return object_specs


def _maze_door_positions(path: list[Position], num_doors: int) -> list[Position]:
    if num_doors <= 0:
        return []
    usable_start = 4
    usable_end = max(usable_start + 1, len(path) - 4)
    positions: list[Position] = []
    for index in range(num_doors):
        fraction = (index + 1) / (num_doors + 1)
        path_index = int(usable_start + fraction * (usable_end - usable_start))
        path_index = max(usable_start, min(usable_end, path_index))
        candidate = path[path_index]
        while candidate in positions and path_index + 1 < len(path) - 2:
            path_index += 1
            candidate = path[path_index]
        positions.append(candidate)
    return positions


def _maze_key_positions(path: list[Position], doors: list[DoorSpec]) -> dict[str, Position]:
    positions: dict[str, Position] = {}
    if not doors:
        return positions

    indexed_doors = sorted(
        (path.index(door.position), door) for door in doors if door.position in path
    )
    previous_index = 1
    for door_index, door in indexed_doors:
        if door.color is None:
            previous_index = door_index
            continue
        key_index = max(previous_index + 1, door_index - 3)
        key_index = min(key_index, max(previous_index + 1, door_index - 1))
        positions[str(door.color)] = path[key_index]
        previous_index = door_index
    return positions


def _maze_table_position(
    path: list[Position],
    occupancy: RoomPlacement,
    rooms: list[RoomSpec],
    final_segment_start: int,
    *,
    avoid_positions: set[Position] | None = None,
) -> Position:
    goal_room = rooms[-1]
    avoided = avoid_positions or set()
    candidates = [
        position
        for position in occupancy[goal_room.id]
        if position not in path
        and position not in avoided
        and any(
            neighbor in occupancy[goal_room.id] or neighbor in path
            for neighbor in _neighbors(position)
        )
    ]
    if candidates:
        return max(candidates, key=lambda position: position[0] + position[1])

    off_path = [
        position
        for position in occupancy[goal_room.id]
        if position not in path and position not in avoided
    ]
    if off_path:
        return max(off_path, key=lambda position: position[0] + position[1])

    return path[min(max(0, len(path) - 2), max(final_segment_start, len(path) - 4))]


def _maze_target_position(
    path: list[Position],
    occupancy: RoomPlacement,
    rooms: list[RoomSpec],
    final_segment_start: int,
    *,
    avoid_positions: set[Position] | None = None,
) -> Position:
    goal_room = rooms[-1]
    avoided = avoid_positions or set()
    candidates = [
        position
        for position in occupancy[goal_room.id]
        if position not in path
        and position not in avoided
        and any(
            neighbor in occupancy[goal_room.id] or neighbor in path
            for neighbor in _neighbors(position)
        )
    ]
    if candidates:
        return max(candidates, key=lambda position: position[0] + position[1])

    off_path = [
        position
        for position in occupancy[goal_room.id]
        if position not in path and position not in avoided
    ]
    if off_path:
        return max(off_path, key=lambda position: position[0] + position[1])

    return path[min(max(0, len(path) - 2), max(final_segment_start, len(path) - 3))]


def _warehouse_obstacles(
    positions: list[Position], room: RoomSpec, rng: Random
) -> list[ObjectSpec]:
    obstacles: list[ObjectSpec] = []
    for index in range(2):
        if not positions:
            break
        obstacle_position = _pop_position(positions, room, rng, preferred="center")
        obstacles.append(
            ObjectSpec(
                id=f"wall_obs_{index + 1}",
                type=EntityType.WALL.value,
                position=obstacle_position,
            )
        )
    return obstacles


def _materialize_goal(
    goal_request: GoalRequest, objects: list[ObjectSpec], doors: list[DoorSpec]
) -> GoalSpec:
    object_ids_by_type: dict[str, list[str]] = {}
    for obj in objects:
        object_ids_by_type.setdefault(str(obj.type), []).append(obj.id)

    if goal_request.type == GoalType.GOTO_POSITION:
        target_id = object_ids_by_type.get(goal_request.target_type or "", [])
        position = _object_position_by_id(objects, target_id[0]) if target_id else None
        return GoalSpec(type=GoalType.GOTO_POSITION, position=position)

    target = None
    required_item = None

    if goal_request.type == GoalType.UNLOCK_DOOR:
        target = doors[0].id if doors else "door_1"
    elif goal_request.target_type is not None:
        ids = object_ids_by_type.get(goal_request.target_type, [])
        target = ids[0] if ids else goal_request.target
    else:
        target = goal_request.target

    if goal_request.required_item_type is not None:
        ids = object_ids_by_type.get(goal_request.required_item_type, [])
        required_item = ids[0] if ids else goal_request.required_item_type

    return GoalSpec(type=goal_request.type, target=target, required_item=required_item)


def _select_room_for_hint(location_hint: LocationHint | str, rooms: list[RoomSpec]) -> RoomSpec:
    hint = location_hint.value if isinstance(location_hint, LocationHint) else location_hint
    if hint == "first_room":
        return rooms[0]
    if hint == "second_room" and len(rooms) >= 2:
        return rooms[1]
    if hint == "third_room" and len(rooms) >= 3:
        return rooms[2]
    if hint == "behind_door":
        return rooms[-1]
    return rooms[0]


def _select_room_for_object_request(
    obj_request,
    rooms: list[RoomSpec],
    room_by_id: dict[str, RoomSpec],
    key_rooms_by_color: dict[str, list[RoomSpec]],
    final_room: RoomSpec,
) -> RoomSpec:
    room = _select_room_for_hint(obj_request.location_hint, rooms)

    if obj_request.type == "key" and obj_request.color is not None:
        key_rooms = key_rooms_by_color.get(str(obj_request.color), [])
        if key_rooms:
            return key_rooms.pop(0)

    if obj_request.on == "table":
        return final_room if obj_request.location_hint in {LocationHint.ANY, "any"} else room

    return room


def _key_rooms_by_color(
    doors: list[DoorSpec],
    room_by_id: dict[str, RoomSpec],
) -> dict[str, list[RoomSpec]]:
    rooms_by_color: dict[str, list[RoomSpec]] = {}
    for door in doors:
        if door.color is None:
            continue
        rooms_by_color.setdefault(str(door.color), []).append(room_by_id[door.connects[0]])
    return rooms_by_color


def _room_progression(rooms: list[RoomSpec]) -> list[RoomSpec]:
    if len(rooms) <= 3:
        return rooms

    rows_by_y: dict[int, list[RoomSpec]] = {}
    for room in rooms:
        rows_by_y.setdefault(room.rect[1], []).append(room)

    progression: list[RoomSpec] = []
    for row_index, y in enumerate(sorted(rows_by_y)):
        row = sorted(rows_by_y[y], key=lambda room: room.rect[0])
        if row_index % 2 == 1:
            row.reverse()
        progression.extend(row)
    return progression


def _pop_position(
    available: list[Position],
    room: RoomSpec,
    rng: Random,
    preferred: str = "random",
) -> Position:
    if not available:
        x, y, width, height = room.rect
        return (x + width // 2, y + height // 2)

    ordered = sorted(available, key=lambda pos: _position_priority(pos, room, preferred))
    position = ordered[0]
    available.remove(position)
    return position


def _position_priority(position: Position, room: RoomSpec, preferred: str) -> tuple[int, int, int]:
    x, y, width, height = room.rect
    center = (x + width // 2, y + height // 2)
    if preferred == "left":
        return (position[0], abs(position[1] - center[1]), abs(position[0] - center[0]))
    if preferred == "right":
        return (-position[0], abs(position[1] - center[1]), abs(position[0] - center[0]))
    if preferred == "center":
        return (
            abs(position[0] - center[0]) + abs(position[1] - center[1]),
            abs(position[0] - center[0]),
            abs(position[1] - center[1]),
        )
    return (abs(position[0] - center[0]), abs(position[1] - center[1]), position[0] + position[1])


def _next_id(base_type: str, counters: dict[str, int], color: Color | str | None = None) -> str:
    counters[base_type] = counters.get(base_type, 0) + 1
    prefix = f"{base_type}_{color}" if color is not None else base_type
    return f"{prefix}_{counters[base_type]}"


def _find_existing_id(objects: list[ObjectSpec], object_type: EntityType) -> str | None:
    for obj in objects:
        if obj.type == object_type:
            return obj.id
    return None


def _find_existing_id_in_room(
    objects: list[ObjectSpec],
    object_type: EntityType,
    room: RoomSpec,
) -> str | None:
    for obj in objects:
        if obj.type != object_type:
            continue
        if _position_in_room(obj.position, room):
            return obj.id
    return None


def _find_existing_id_at_position(
    objects: list[ObjectSpec],
    object_type: EntityType,
    position: Position,
) -> str | None:
    for obj in objects:
        if obj.type == object_type and obj.position == position:
            return obj.id
    return None


def _object_position_by_id(objects: list[ObjectSpec], object_id: str) -> Position:
    for obj in objects:
        if obj.id == object_id:
            return obj.position
    raise ValueError(f"unknown object id: {object_id}")


def _position_in_room(position: Position, room: RoomSpec) -> bool:
    x, y, width, height = room.rect
    return x < position[0] < x + width - 1 and y < position[1] < y + height - 1


def _neighbors(position: Position) -> list[Position]:
    x, y = position
    return [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]


def _door_id(index: int, color: Color | str | None) -> str:
    if color is None:
        return f"door_{index}"
    color_value = color.value if isinstance(color, Color) else color
    return f"door_{color_value}_{index}"


def _scene_name(request: SceneRequest) -> str:
    return f"{request.theme}_{request.family}_{request.seed}"


def _carve_maze(width: int, height: int, rng: Random) -> set[Position]:
    cell_positions = [(x, y) for y in range(1, height - 1, 2) for x in range(1, width - 1, 2)]
    parent = {cell: cell for cell in cell_positions}
    rank = {cell: 0 for cell in cell_positions}

    def find(cell: Position) -> Position:
        root = cell
        while parent[root] != root:
            root = parent[root]
        while parent[cell] != cell:
            parent[cell], cell = root, parent[cell]
        return root

    def union(first: Position, second: Position) -> bool:
        first_root = find(first)
        second_root = find(second)
        if first_root == second_root:
            return False
        if rank[first_root] < rank[second_root]:
            first_root, second_root = second_root, first_root
        parent[second_root] = first_root
        if rank[first_root] == rank[second_root]:
            rank[first_root] += 1
        return True

    edges: list[tuple[Position, Position, Position]] = []
    for cell in cell_positions:
        x, y = cell
        for dx, dy in ((2, 0), (0, 2)):
            neighbor = (x + dx, y + dy)
            if neighbor in parent:
                wall = ((x + neighbor[0]) // 2, (y + neighbor[1]) // 2)
                edges.append((cell, neighbor, wall))

    rng.shuffle(edges)
    open_cells = set(cell_positions)
    for first, second, wall in edges:
        if union(first, second):
            open_cells.add(wall)

    start = (1, 1)
    goal = (width - 3, height - 3)
    open_cells.add(start)
    open_cells.add(goal)
    return open_cells


def _shortest_path(start: Position, goal: Position, open_cells: set[Position]) -> list[Position]:
    queue: deque[Position] = deque([start])
    parents: dict[Position, Position | None] = {start: None}
    directions = [(1, 0), (-1, 0), (0, 1), (0, -1)]

    while queue:
        position = queue.popleft()
        if position == goal:
            break
        for dx, dy in directions:
            neighbor = (position[0] + dx, position[1] + dy)
            if neighbor not in open_cells or neighbor in parents:
                continue
            parents[neighbor] = position
            queue.append(neighbor)

    if goal not in parents:
        return []

    path = [goal]
    cursor: Position | None = goal
    while cursor is not None:
        parent = parents[cursor]
        if parent is None:
            break
        path.append(parent)
        cursor = parent
    path.reverse()
    return path


def _render_preview(spec: SceneSpec, preview_path: Path) -> None:
    pygame.init()
    surface = pygame.Surface((spec.width * TILE_SIZE, spec.height * TILE_SIZE))
    surface.fill((24, 24, 28))

    for room in spec.rooms:
        x, y, width, height = room.rect
        rect = pygame.Rect(x * TILE_SIZE, y * TILE_SIZE, width * TILE_SIZE, height * TILE_SIZE)
        pygame.draw.rect(surface, (52, 62, 72), rect)
        pygame.draw.rect(surface, (110, 120, 128), rect, width=2)

    for door in spec.doors:
        dx, dy = door.position
        pygame.draw.rect(
            surface,
            _color_for_door(door),
            pygame.Rect(dx * TILE_SIZE + 4, dy * TILE_SIZE + 4, TILE_SIZE - 8, TILE_SIZE - 8),
        )

    for obj in spec.objects:
        ox, oy = obj.position
        rect = pygame.Rect(ox * TILE_SIZE + 3, oy * TILE_SIZE + 3, TILE_SIZE - 6, TILE_SIZE - 6)
        pygame.draw.rect(surface, _color_for_object(obj), rect)

    ax, ay = spec.agent.position
    pygame.draw.circle(
        surface,
        (255, 255, 255),
        (ax * TILE_SIZE + TILE_SIZE // 2, ay * TILE_SIZE + TILE_SIZE // 2),
        TILE_SIZE // 3,
    )
    pygame.image.save(surface, preview_path)
    pygame.quit()


def _color_for_door(door: DoorSpec) -> tuple[int, int, int]:
    if str(door.color) == "red":
        return (180, 60, 60)
    if str(door.color) == "blue":
        return (70, 100, 190)
    if str(door.color) == "green":
        return (60, 160, 90)
    if str(door.color) == "yellow":
        return (220, 190, 70)
    if str(door.color) == "purple":
        return (145, 92, 180)
    if str(door.color) == "grey":
        return (150, 150, 160)
    if str(door.color) == "orange":
        return (220, 140, 60)
    if str(door.color) == "brown":
        return (140, 100, 70)
    if str(door.color) == "pink":
        return (220, 130, 180)
    if str(door.color) == "white":
        return (230, 230, 230)
    if str(door.color) == "black":
        return (40, 40, 40)
    return (170, 170, 170)


def _color_for_object(obj: ObjectSpec) -> tuple[int, int, int]:
    if obj.type == EntityType.WALL:
        return (80, 80, 90)
    if obj.type == EntityType.TABLE:
        return (136, 102, 74)
    if obj.type == EntityType.CAN:
        return (210, 80, 80)
    if obj.type == EntityType.BOX:
        return (168, 126, 76)
    if obj.type == EntityType.KEY:
        return _color_for_door(
            DoorSpec(id="tmp", position=(0, 0), color=obj.color, connects=("a", "b"))
        )
    if obj.type == EntityType.GOAL:
        return (90, 190, 120)
    if obj.type == EntityType.SWITCH:
        return (180, 90, 180)
    obj_def = get_object_def(obj.type)
    if obj_def is not None:
        if obj_def.dangerous:
            return (192, 76, 76)
        if obj_def.blocks_movement:
            return (110, 110, 120)
        if obj_def.pickupable:
            return (180, 180, 180)
    return (190, 190, 190)

"""Procedural scene generation."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from random import Random

import pygame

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
    adjacency = list(zip(rooms, rooms[1:]))
    doors = _make_graph_doors(request.locked_doors, adjacency)

    occupancy = _room_floor_positions(rooms)
    agent_position = _pop_position(
        occupancy[rooms[0].id], room_by_id[rooms[0].id], rng, preferred="left"
    )

    object_specs = _materialize_objects(request, rooms, occupancy, room_by_id, rng)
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
            ObjectSpec(id="table_1", type=EntityType.TABLE, position=table_position)
        )
    if not any(obj.type == EntityType.GOAL for obj in object_specs) and request.goal.type in {
        GoalType.PLACE_OBJECT,
        GoalType.REACH_GOAL,
    }:
        goal_position = _pop_position(occupancy[room.id], room, rng, preferred="right")
        object_specs.append(ObjectSpec(id="goal_1", type=EntityType.GOAL, position=goal_position))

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
    if door_requests:
        midpoint = path[max(2, len(path) // 2)]
        blocked_cells.add(midpoint)
        door_request = door_requests[0]
        door_specs.append(
            DoorSpec(
                id=_door_id(1, door_request.color),
                position=midpoint,
                color=door_request.color,
                locked=door_request.locked,
                connects=("maze_start", "maze_goal"),
            )
        )
    else:
        midpoint = None

    wall_objects: list[ObjectSpec] = []
    wall_index = 1
    for y in range(height):
        for x in range(width):
            if (x, y) in open_cells or (x, y) in blocked_cells:
                continue
            wall_objects.append(
                ObjectSpec(id=f"wall_{wall_index}", type=EntityType.WALL, position=(x, y))
            )
            wall_index += 1

    rooms = [
        RoomSpec(id="maze_start", rect=(1, 1, max(2, width // 2 - 1), height - 2)),
        RoomSpec(id="maze_goal", rect=(width // 2, 1, width - width // 2 - 1, height - 2)),
    ]
    occupancy = {"maze_start": [], "maze_goal": []}
    for cell in open_cells:
        if midpoint is not None and cell == midpoint:
            continue
        if cell[0] < width // 2:
            occupancy["maze_start"].append(cell)
        else:
            occupancy["maze_goal"].append(cell)

    object_specs = _materialize_maze_objects(request, occupancy, rooms, rng, path, midpoint)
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
    right_x, right_y, _, right_h = right.rect
    shared_y = max(left_y, right_y) + min(left_h, right_h) // 2
    return (left_x + left_w - 1, shared_y)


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
) -> list[ObjectSpec]:
    object_specs: list[ObjectSpec] = []
    counters: dict[str, int] = {}
    final_room = rooms[-1]

    for obj_request in request.objects:
        room = _select_room_for_hint(obj_request.location_hint, rooms)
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
                    ObjectSpec(id=table_id, type=EntityType.TABLE, position=table_position)
                )
                support_id = table_id
            position = _object_position_by_id(object_specs, support_id)

        object_specs.append(
            ObjectSpec(
                id=_next_id(obj_request.type, counters, obj_request.color),
                type=EntityType(obj_request.type),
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
            ObjectSpec(id=_next_id("goal", counters), type=EntityType.GOAL, position=position)
        )

    return object_specs


def _materialize_maze_objects(
    request: SceneRequest,
    occupancy: RoomPlacement,
    rooms: list[RoomSpec],
    rng: Random,
    path: list[Position],
    midpoint: Position | None,
) -> list[ObjectSpec]:
    object_specs: list[ObjectSpec] = []
    counters: dict[str, int] = {}
    final_path_cell = path[-1]

    for obj_request in request.objects:
        if obj_request.type == "goal":
            position = final_path_cell
        elif obj_request.type == "key":
            position = path[2] if len(path) > 3 else path[1]
        elif midpoint is not None and obj_request.location_hint in {
            LocationHint.BEHIND_DOOR,
            "behind_door",
        }:
            position = path[min(len(path) - 1, len(path) // 2 + 2)]
        else:
            room = _select_room_for_hint(obj_request.location_hint, rooms)
            position = _pop_position(occupancy[room.id], room, rng)

        support_id = None
        if obj_request.on == "table":
            table_id = _next_id("table", counters)
            object_specs.append(ObjectSpec(id=table_id, type=EntityType.TABLE, position=position))
            support_id = table_id

        object_specs.append(
            ObjectSpec(
                id=_next_id(obj_request.type, counters, obj_request.color),
                type=EntityType(obj_request.type),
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
                id=_next_id("goal", counters), type=EntityType.GOAL, position=final_path_cell
            )
        )

    return object_specs


def _warehouse_obstacles(
    positions: list[Position], room: RoomSpec, rng: Random
) -> list[ObjectSpec]:
    obstacles: list[ObjectSpec] = []
    for index in range(2):
        if not positions:
            break
        obstacle_position = _pop_position(positions, room, rng, preferred="center")
        obstacles.append(
            ObjectSpec(id=f"wall_obs_{index + 1}", type=EntityType.WALL, position=obstacle_position)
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


def _object_position_by_id(objects: list[ObjectSpec], object_id: str) -> Position:
    for obj in objects:
        if obj.id == object_id:
            return obj.position
    raise ValueError(f"unknown object id: {object_id}")


def _position_in_room(position: Position, room: RoomSpec) -> bool:
    x, y, width, height = room.rect
    return x < position[0] < x + width - 1 and y < position[1] < y + height - 1


def _door_id(index: int, color: Color | str | None) -> str:
    if color is None:
        return f"door_{index}"
    color_value = color.value if isinstance(color, Color) else color
    return f"door_{color_value}_{index}"


def _scene_name(request: SceneRequest) -> str:
    return f"{request.theme}_{request.family}_{request.seed}"


def _carve_maze(width: int, height: int, rng: Random) -> set[Position]:
    start = (1, 1)
    open_cells: set[Position] = {start}
    stack = [start]
    directions = [(2, 0), (-2, 0), (0, 2), (0, -2)]

    while stack:
        current = stack[-1]
        neighbors = []
        for dx, dy in directions:
            nx, ny = current[0] + dx, current[1] + dy
            if 1 <= nx < width - 1 and 1 <= ny < height - 1 and (nx, ny) not in open_cells:
                neighbors.append((nx, ny))
        if not neighbors:
            stack.pop()
            continue
        next_cell = rng.choice(neighbors)
        wall = ((current[0] + next_cell[0]) // 2, (current[1] + next_cell[1]) // 2)
        open_cells.add(wall)
        open_cells.add(next_cell)
        stack.append(next_cell)

    open_cells.add((width - 3, height - 3))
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
    return (190, 190, 190)

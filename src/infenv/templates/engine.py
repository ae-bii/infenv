"""Wave 1 MiniGrid-style template generation."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from collections.abc import Callable
from typing import TYPE_CHECKING

from infenv.registry.colors import DEFAULT_COLORS
from infenv.registry.colors import normalize_color
from infenv.registry.objects import OBJECT_DEFS
from infenv.schema import AgentSpec
from infenv.schema import DoorSpec
from infenv.schema import GoalExpr
from infenv.schema import ObjectSpec
from infenv.schema import RoomSpec
from infenv.schema import SceneSpec

Position = tuple[int, int]

if TYPE_CHECKING:
    from infenv.parser import TaskRequest

WAVE1_TEMPLATE_NAMES: tuple[str, ...] = (
    "empty",
    "door_key",
    "unlock",
    "unlock_pickup",
    "four_rooms",
    "multi_room",
    "goto_object",
    "goto_door",
    "fetch",
    "put_near",
    "red_blue_door",
)

SUPPORTED_TEMPLATE_NAMES = set(WAVE1_TEMPLATE_NAMES)
DEFAULT_PICKUPABLE_TYPES: tuple[str, ...] = ("ball", "can", "box", "key")


@dataclass(slots=True)
class TemplateSceneBuilder:
    """Mutable helper for assembling a template scene."""

    name: str
    seed: int
    width: int
    height: int
    theme: str
    mission: str
    rooms: list[RoomSpec] = field(default_factory=list)
    doors: list[DoorSpec] = field(default_factory=list)
    objects: list[ObjectSpec] = field(default_factory=list)
    agent_position: Position | None = None
    goal_expr: GoalExpr | None = None
    _room_positions: dict[str, list[Position]] = field(default_factory=dict, init=False)
    _rooms_by_id: dict[str, RoomSpec] = field(default_factory=dict, init=False)
    _counters: dict[str, int] = field(default_factory=dict, init=False)
    _reserved_positions: set[Position] = field(default_factory=set, init=False)

    def add_room(self, room_id: str, rect: tuple[int, int, int, int]) -> RoomSpec:
        room = RoomSpec(id=room_id, rect=rect)
        self.rooms.append(room)
        self._rooms_by_id[room_id] = room
        self._room_positions[room_id] = _room_floor_positions(room)
        return room

    def add_door(
        self,
        *,
        index: int,
        position: Position,
        color: str | None,
        locked: bool,
        connects: tuple[str, str],
    ) -> DoorSpec:
        door = DoorSpec(
            id=_door_id(index, color),
            position=position,
            color=normalize_color(color),
            locked=locked,
            connects=connects,
        )
        self.doors.append(door)
        self._reserved_positions.add(position)
        return door

    def set_agent(self, room_id: str, *, preferred: str = "left") -> Position:
        position = self._choose_position(room_id, preferred=preferred)
        self.agent_position = position
        return position

    def add_goal_tile(
        self,
        room_id: str,
        *,
        color: str | None = None,
        preferred: str = "right",
        object_id: str | None = None,
    ) -> ObjectSpec:
        return self.add_object(
            "goal",
            room_id,
            color=color,
            preferred=preferred,
            object_id=object_id,
            pickup=False,
        )

    def add_object(
        self,
        object_type: str,
        room_id: str,
        *,
        color: str | None = None,
        preferred: str = "random",
        position: Position | None = None,
        object_id: str | None = None,
        on: str | None = None,
        pickup: bool | None = None,
        state: dict[str, object] | None = None,
        contains: str | None = None,
    ) -> ObjectSpec:
        if position is None:
            position = self._choose_position(room_id, preferred=preferred)
        else:
            self._reserve_position(position)

        object_spec = ObjectSpec(
            id=object_id or _next_id(object_type, self._counters, color),
            type=object_type,
            position=position,
            color=normalize_color(color),
            state=dict(state or {}),
            contains=contains,
            on=on,
            pickup=pickup,
        )
        self.objects.append(object_spec)
        return object_spec

    def build(self) -> SceneSpec:
        if self.agent_position is None:
            if not self.rooms:
                raise ValueError("template scene requires at least one room")
            self.set_agent(self.rooms[0].id)

        agent_position = self.agent_position
        assert agent_position is not None

        return SceneSpec(
            name=self.name,
            seed=self.seed,
            width=self.width,
            height=self.height,
            theme=self.theme,
            rooms=self.rooms,
            doors=self.doors,
            objects=self.objects,
            agent=AgentSpec(position=agent_position, inventory=[]),
            goal_expr=self.goal_expr,
            mission=self.mission,
        )

    def _choose_position(self, room_id: str, *, preferred: str = "random") -> Position:
        room = self._rooms_by_id[room_id]
        available = [
            position
            for position in self._room_positions[room_id]
            if position not in self._reserved_positions
        ]
        if not available:
            x, y, width, height = room.rect
            fallback = (x + width // 2, y + height // 2)
            self._reserved_positions.add(fallback)
            return fallback

        ordered = sorted(
            available, key=lambda position: _position_priority(position, room, preferred)
        )
        chosen = ordered[0]
        self._reserve_position(chosen)
        return chosen

    def _reserve_position(self, position: Position) -> None:
        self._reserved_positions.add(position)
        for positions in self._room_positions.values():
            if position in positions:
                positions.remove(position)


def generate_template_scene(
    request: TaskRequest,
    *,
    template_name: str | None = None,
) -> SceneSpec:
    """Generate a SceneSpec for a supported wave-1 template."""
    template = _normalize_template_name(template_name or request.template)
    if template not in SUPPORTED_TEMPLATE_NAMES:
        raise NotImplementedError(f"template {template!r} is not implemented yet")

    generator = _TEMPLATE_GENERATORS[template]
    return generator(request)


def _generate_empty(request: TaskRequest) -> SceneSpec:
    builder = TemplateSceneBuilder(
        name=_scene_name(request, "empty"),
        seed=request.seed,
        width=max(request.width, 8),
        height=max(request.height, 8),
        theme=request.template,
        mission=request.mission,
    )
    builder.add_room("room_1", (1, 1, builder.width - 2, builder.height - 2))
    builder.set_agent("room_1", preferred="left")

    goal_color = _choose_color(request, 0, default="green")
    goal = builder.add_goal_tile("room_1", color=goal_color, preferred="right")
    builder.goal_expr = _goal_expr("reached", object=goal.id)
    return builder.build()


def _generate_door_key(request: TaskRequest) -> SceneSpec:
    builder = _build_two_room_builder(request, "door_key", min_width=15, min_height=8)
    key_color = _choose_color(request, 0, default="red")
    builder.add_object(
        "key",
        "room_1",
        color=key_color,
        preferred="left",
        pickup=True,
    )
    goal = builder.add_goal_tile(
        "room_2", color=_choose_color(request, 1, default="green"), preferred="right"
    )
    door = builder.doors[0]
    builder.goal_expr = _sequence(
        _goal_expr("unlocked", object=door.id),
        _goal_expr("reached", object=goal.id),
    )
    return builder.build()


def _generate_unlock(request: TaskRequest) -> SceneSpec:
    builder = _build_two_room_builder(request, "unlock", min_width=15, min_height=8)
    key_color = _choose_color(request, 0, default="red")
    builder.add_object("key", "room_1", color=key_color, preferred="left", pickup=True)
    door = builder.doors[0]
    builder.goal_expr = _goal_expr("unlocked", object=door.id)
    return builder.build()


def _generate_unlock_pickup(request: TaskRequest) -> SceneSpec:
    builder = _build_two_room_builder(request, "unlock_pickup", min_width=15, min_height=8)
    key_color = _choose_color(request, 0, default="red")
    target_color = _choose_color(request, 1, default=key_color)
    target_type = _choose_pickupable_type(request, fallback="ball", exclude={"key"})
    builder.add_object("key", "room_1", color=key_color, preferred="left", pickup=True)
    target = builder.add_object(
        target_type,
        "room_2",
        color=target_color,
        preferred="right",
        pickup=True,
    )
    door = builder.doors[0]
    builder.goal_expr = _sequence(
        _goal_expr("unlocked", object=door.id),
        _goal_expr("picked_up", object=target.id),
    )
    return builder.build()


def _generate_four_rooms(request: TaskRequest) -> SceneSpec:
    builder = _build_chain_builder(
        request,
        "four_rooms",
        num_rooms=4,
        min_width=15,
        min_height=11,
        locked=False,
    )
    target_room = _room_name_for_index(4)
    target_type = _choose_target_type(request, fallback="box")
    target_color = _choose_color(request, 0, default="yellow")
    target = builder.add_object(target_type, target_room, color=target_color, preferred="right")
    builder.goal_expr = _goal_expr("adjacent", object=target.id)
    return builder.build()


def _generate_multi_room(request: TaskRequest) -> SceneSpec:
    num_rooms = request.num_rooms or max(3, request.difficulty + 1)
    rows = (num_rooms + 1) // 2 if num_rooms > 3 else 1
    builder = _build_chain_builder(
        request,
        "multi_room",
        num_rooms=num_rooms,
        min_width=22 if num_rooms <= 3 else 15,
        min_height=8 if num_rooms <= 3 else 4 * rows + 2,
        locked=False,
    )
    target_room = _room_name_for_index(num_rooms)
    target_type = _choose_target_type(request, fallback="box")
    target_color = _choose_color(request, 0, default="yellow")
    target = builder.add_object(target_type, target_room, color=target_color, preferred="right")
    builder.goal_expr = _goal_expr("adjacent", object=target.id)
    return builder.build()


def _generate_goto_object(request: TaskRequest) -> SceneSpec:
    builder = _build_open_builder(request, "goto_object")
    target_type = _choose_target_type(request, fallback="box")
    target_color = _choose_color(request, 0, default="yellow")
    target = builder.add_object(target_type, "room_1", color=target_color, preferred="right")
    _add_clutter(builder, request, room_id="room_1", exclude={target.type, "goal"})
    builder.goal_expr = _goal_expr("adjacent", object=target.id)
    return builder.build()


def _generate_goto_door(request: TaskRequest) -> SceneSpec:
    builder = _build_chain_builder(
        request,
        "goto_door",
        num_rooms=3,
        min_width=22,
        min_height=8,
        locked=False,
    )
    target_color = _choose_color(request, 0, default="blue")
    target_door = builder.doors[0]
    target_door = DoorSpec(
        id=target_door.id,
        position=target_door.position,
        color=normalize_color(target_color),
        locked=target_door.locked,
        connects=target_door.connects,
    )
    builder.doors[0] = target_door
    if len(builder.doors) > 1:
        builder.doors[1] = DoorSpec(
            id=builder.doors[1].id,
            position=builder.doors[1].position,
            color=normalize_color(_choose_color(request, 1, default="red")),
            locked=builder.doors[1].locked,
            connects=builder.doors[1].connects,
        )
    builder.goal_expr = _goal_expr("adjacent", object=target_door.id)
    return builder.build()


def _generate_fetch(request: TaskRequest) -> SceneSpec:
    builder = _build_open_builder(request, "fetch")
    target_type = _choose_pickupable_type(request, fallback="ball")
    target_color = _choose_color(request, 0, default="purple")
    target = builder.add_object(
        target_type, "room_1", color=target_color, preferred="right", pickup=True
    )
    _add_clutter(builder, request, room_id="room_1", exclude={target.type, "goal"})
    builder.goal_expr = _goal_expr("picked_up", object=target.id)
    return builder.build()


def _generate_put_near(request: TaskRequest) -> SceneSpec:
    builder = _build_open_builder(request, "put_near")
    source_type, target_type = _choose_put_near_types(request)
    source = builder.add_object(
        source_type,
        "room_1",
        color=_choose_color(request, 0, default="red"),
        preferred="left",
        pickup=True,
    )
    target = builder.add_object(
        target_type,
        "room_1",
        color=_choose_color(request, 1, default="blue"),
        preferred="right",
        pickup=OBJECT_DEFS[target_type].pickupable,
    )
    _add_clutter(builder, request, room_id="room_1", exclude={source.type, target.type, "goal"})
    builder.goal_expr = _sequence(
        _goal_expr("picked_up", object=source.id),
        _goal_expr("object_near", object=source.id, target=target.id),
    )
    return builder.build()


def _generate_red_blue_door(request: TaskRequest) -> SceneSpec:
    builder = _build_chain_builder(
        request,
        "red_blue_door",
        num_rooms=3,
        min_width=22,
        min_height=8,
        locked=True,
    )
    red_door, blue_door = builder.doors[:2]
    builder.doors[0] = DoorSpec(
        id=red_door.id,
        position=red_door.position,
        color=normalize_color(_choose_color(request, 0, default="red")),
        locked=True,
        connects=red_door.connects,
    )
    builder.doors[1] = DoorSpec(
        id=blue_door.id,
        position=blue_door.position,
        color=normalize_color(_choose_color(request, 1, default="blue")),
        locked=True,
        connects=blue_door.connects,
    )
    builder.add_object("key", "room_1", color=builder.doors[0].color, preferred="left", pickup=True)
    builder.add_object(
        "key", "room_2", color=builder.doors[1].color, preferred="right", pickup=True
    )
    builder.goal_expr = _sequence(
        _goal_expr("unlocked", object=builder.doors[0].id),
        _goal_expr("unlocked", object=builder.doors[1].id),
    )
    return builder.build()


_TEMPLATE_GENERATORS: dict[str, Callable[[TaskRequest], SceneSpec]] = {
    "empty": _generate_empty,
    "door_key": _generate_door_key,
    "unlock": _generate_unlock,
    "unlock_pickup": _generate_unlock_pickup,
    "four_rooms": _generate_four_rooms,
    "multi_room": _generate_multi_room,
    "goto_object": _generate_goto_object,
    "goto_door": _generate_goto_door,
    "fetch": _generate_fetch,
    "put_near": _generate_put_near,
    "red_blue_door": _generate_red_blue_door,
}


def _build_open_builder(request: TaskRequest, template: str) -> TemplateSceneBuilder:
    width = max(request.width, 8)
    height = max(request.height, 8)
    builder = TemplateSceneBuilder(
        name=_scene_name(request, template),
        seed=request.seed,
        width=width,
        height=height,
        theme=template,
        mission=request.mission,
    )
    builder.add_room("room_1", (1, 1, width - 2, height - 2))
    builder.set_agent("room_1", preferred="left")
    return builder


def _build_two_room_builder(
    request: TaskRequest,
    template: str,
    *,
    min_width: int,
    min_height: int,
) -> TemplateSceneBuilder:
    builder = _build_chain_builder(
        request,
        template,
        num_rooms=2,
        min_width=min_width,
        min_height=min_height,
        locked=True,
    )
    return builder


def _build_chain_builder(
    request: TaskRequest,
    template: str,
    *,
    num_rooms: int,
    min_width: int,
    min_height: int,
    locked: bool,
) -> TemplateSceneBuilder:
    width = max(request.width, min_width)
    height = max(request.height, min_height)
    builder = TemplateSceneBuilder(
        name=_scene_name(request, template),
        seed=request.seed,
        width=width,
        height=height,
        theme=template,
        mission=request.mission,
    )
    rooms = _make_chain_rooms(width, height, num_rooms)
    for room in rooms:
        builder.add_room(room.id, room.rect)

    progression = _room_progression(rooms)
    adjacency = list(zip(progression, progression[1:]))
    door_colors = _template_door_colors(request, len(adjacency))
    for index, (left, right) in enumerate(adjacency, start=1):
        door_position = _door_position_between(left, right)
        color = door_colors[index - 1] if index - 1 < len(door_colors) else None
        builder.add_door(
            index=index,
            position=door_position,
            color=color,
            locked=locked,
            connects=(left.id, right.id),
        )

    if builder.rooms:
        builder.set_agent(builder.rooms[0].id, preferred="left")
    return builder


def _choose_color(request: TaskRequest, index: int, *, default: str) -> str:
    if request.colors:
        if index < len(request.colors):
            return normalize_color(request.colors[index]) or default
    return default


def _choose_target_type(request: TaskRequest, *, fallback: str) -> str:
    for object_type in request.object_types:
        normalized = object_type.strip().lower()
        if normalized in {"goal", "door", "key", "table", "wall"}:
            continue
        if normalized in OBJECT_DEFS:
            return normalized
    return fallback


def _choose_pickupable_type(
    request: TaskRequest,
    *,
    fallback: str,
    exclude: set[str] | None = None,
) -> str:
    excluded = exclude or set()
    for object_type in request.object_types:
        normalized = object_type.strip().lower()
        if normalized in excluded:
            continue
        object_def = OBJECT_DEFS.get(normalized)
        if object_def is not None and object_def.pickupable:
            return normalized
    for object_type in DEFAULT_PICKUPABLE_TYPES:
        if object_type not in excluded:
            return object_type
    return fallback


def _choose_put_near_types(request: TaskRequest) -> tuple[str, str]:
    pickupable = _choose_pickupable_type(request, fallback="ball")
    target = _choose_target_type(request, fallback="box")
    if target == pickupable:
        target = "box" if pickupable != "box" else "goal"
    return pickupable, target


def _template_door_colors(request: TaskRequest, count: int) -> list[str | None]:
    if request.colors:
        return [
            normalize_color(request.colors[index % len(request.colors)]) for index in range(count)
        ]
    if count == 2:
        return ["red", "blue"]
    if count >= 3:
        return [DEFAULT_COLORS[index % len(DEFAULT_COLORS)] for index in range(count)]
    return [None for _ in range(count)]


def _add_clutter(
    builder: TemplateSceneBuilder,
    request: TaskRequest,
    *,
    room_id: str,
    exclude: set[str],
) -> None:
    clutter = max(request.num_distractors, max(0, request.difficulty - 1))
    candidates = [
        object_type
        for object_type in (*request.object_types, *DEFAULT_PICKUPABLE_TYPES, "distractor")
        if object_type not in exclude and object_type in OBJECT_DEFS
    ]
    if not candidates:
        candidates = ["ball", "box", "can"]

    for index in range(clutter):
        object_type = candidates[index % len(candidates)]
        color = _choose_color(
            request, index + 2, default=DEFAULT_COLORS[(index + 2) % len(DEFAULT_COLORS)]
        )
        builder.add_object(
            object_type,
            room_id,
            color=color,
            preferred="center",
            pickup=OBJECT_DEFS[object_type].pickupable,
        )


def _goal_expr(predicate: str, **args: object) -> GoalExpr:
    return GoalExpr(kind="predicate", predicate=predicate, args=dict(args))


def _sequence(*children: GoalExpr) -> GoalExpr:
    return GoalExpr(kind="sequence", children=list(children))


def _make_chain_rooms(width: int, height: int, num_rooms: int) -> list[RoomSpec]:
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


def _room_floor_positions(room: RoomSpec) -> list[Position]:
    x, y, width, height = room.rect
    positions = []
    for py in range(y + 1, y + height - 1):
        for px in range(x + 1, x + width - 1):
            positions.append((px, py))
    return positions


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


def _door_id(index: int, color: str | None) -> str:
    if color is None:
        return f"door_{index}"
    return f"{color}_door_{index}"


def _next_id(base_type: str, counters: dict[str, int], color: str | None = None) -> str:
    counters[base_type] = counters.get(base_type, 0) + 1
    prefix = f"{base_type}_{color}" if color is not None else base_type
    return f"{prefix}_{counters[base_type]}"


def _scene_name(request: TaskRequest, template: str) -> str:
    return f"{template}_{request.seed}"


def _room_name_for_index(index: int) -> str:
    return f"room_{index}"


def _normalize_template_name(template_name: str) -> str:
    return template_name.strip().lower()

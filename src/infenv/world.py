"""Gridworld runtime."""

from __future__ import annotations

import copy
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from infenv.registry.objects import get_object_def
from infenv.schema import EntityType, GoalSpec, GoalType, Position, SceneSpec
from infenv.schema import goal_is_satisfied


class Action(StrEnum):
    """Supported gridworld actions."""

    UP = "up"
    DOWN = "down"
    LEFT = "left"
    RIGHT = "right"
    PICKUP = "pickup"
    DROP = "drop"
    TOGGLE = "toggle"
    WAIT = "wait"


class DoorRuntime(BaseModel):
    """Mutable door state for the world runtime."""

    model_config = ConfigDict(extra="forbid")

    id: str
    position: Position
    color: str | None = None
    locked: bool = False
    open: bool = False


class ObjectRuntime(BaseModel):
    """Mutable object state for the world runtime."""

    model_config = ConfigDict(extra="forbid")

    id: str
    type: str
    position: Position
    color: str | None = None
    on: str | None = None
    pickup: bool = False
    carried: bool = False
    state: dict[str, object] = Field(default_factory=dict)
    contains: str | None = None
    hidden: bool = False


class Observation(BaseModel):
    """World observation for humans and agents."""

    model_config = ConfigDict(extra="forbid")

    symbolic: dict[str, object]
    grid: list[str]


class World:
    """Gridworld runtime built from a scene specification."""

    def __init__(self, spec: SceneSpec):
        self.spec = SceneSpec.model_validate(spec.model_dump())
        self._initial_spec = SceneSpec.model_validate(spec.model_dump())
        self.reset()

    def reset(self) -> None:
        """Reset runtime state back to the original scene."""
        self.agent_position = self._initial_spec.agent.position
        self.inventory = list(self._initial_spec.agent.inventory)
        self.step_count = 0
        self.done = False
        self.success = False
        self.failed = False
        self.failure_reason = None
        self.event_log: list[str] = []
        self.last_event: str | None = None

        contained_ids = {
            obj.contains for obj in self._initial_spec.objects if obj.contains is not None
        }

        self.doors = {
            door.id: DoorRuntime(
                id=door.id,
                position=door.position,
                color=str(door.color) if door.color is not None else None,
                locked=door.locked,
                open=False,
            )
            for door in self._initial_spec.doors
        }
        self.objects = {
            obj.id: ObjectRuntime(
                id=obj.id,
                type=obj.type,
                position=obj.position,
                color=str(obj.color) if obj.color is not None else None,
                on=obj.on,
                pickup=obj.pickup if obj.pickup is not None else False,
                carried=obj.id in self.inventory,
                state=dict(obj.state),
                contains=obj.contains,
                hidden=bool(obj.state.get("hidden", False)) or obj.id in contained_ids,
            )
            for obj in self._initial_spec.objects
        }
        self.base_walkable_positions = self._compute_base_walkable_positions()
        self._current_room_id = self._room_id_at(self.agent_position)
        self._update_goal_status()

    def clone(self) -> "World":
        """Create a deep copy of the current runtime state."""
        clone = object.__new__(World)
        clone.spec = self.spec
        clone._initial_spec = self._initial_spec
        clone.agent_position = self.agent_position
        clone.inventory = list(self.inventory)
        clone.step_count = self.step_count
        clone.done = self.done
        clone.success = self.success
        clone.failed = self.failed
        clone.failure_reason = self.failure_reason
        clone.event_log = list(self.event_log)
        clone.last_event = self.last_event
        clone.doors = {door_id: door.model_copy(deep=False) for door_id, door in self.doors.items()}
        clone.objects = {
            object_id: _clone_object_runtime(obj) for object_id, obj in self.objects.items()
        }
        clone.base_walkable_positions = set(self.base_walkable_positions)
        clone._current_room_id = self._current_room_id
        return clone

    def state_key(self) -> tuple[object, ...]:
        """Return a hashable representation of the current runtime state."""
        door_state = tuple(
            sorted(
                (
                    door.id,
                    door.position,
                    door.locked,
                    door.open,
                )
                for door in self.doors.values()
            )
        )
        object_state = tuple(
            sorted(
                (
                    obj.id,
                    obj.position,
                    obj.on,
                    obj.carried,
                    obj.hidden,
                    obj.contains,
                    _freeze_value(obj.state),
                )
                for obj in self.objects.values()
                if _is_dynamic_object(obj)
            )
        )
        return (
            self.agent_position,
            tuple(self.inventory),
            door_state,
            object_state,
            self.done,
            self.success,
            self.failed,
            self.failure_reason,
        )

    def step(self, action: Action) -> Observation:
        """Advance the world by one action."""
        if self.done:
            return self.observe()

        self.step_count += 1
        self.last_event = None

        if action in {Action.UP, Action.DOWN, Action.LEFT, Action.RIGHT}:
            self._move(action)
        elif action == Action.PICKUP:
            self._pickup()
        elif action == Action.DROP:
            self._drop()
        elif action == Action.TOGGLE:
            self._toggle()
        elif action == Action.WAIT:
            self._record_unique_event("wait")

        if not self.failed:
            self._step_dynamic_objects()
        if not self.failed:
            self._update_goal_status()
        else:
            self.done = True
        return self.observe()

    def observe(self) -> Observation:
        """Return both symbolic and grid observations."""
        symbolic: dict[str, object] = {
            "agent_position": self.agent_position,
            "inventory": list(self.inventory),
            "doors": {
                door_id: {
                    "position": door.position,
                    "locked": door.locked,
                    "open": door.open,
                    "color": door.color,
                }
                for door_id, door in self.doors.items()
            },
            "objects": {
                object_id: {
                    "type": str(obj.type),
                    "position": obj.position,
                    "on": obj.on,
                    "pickup": obj.pickup,
                    "carried": obj.carried,
                    "state": dict(obj.state),
                    "contains": obj.contains,
                    "hidden": obj.hidden,
                }
                for object_id, obj in self.objects.items()
                if not obj.hidden
            },
            "events": list(self.event_log),
            "step_count": self.step_count,
            "done": self.done,
            "success": self.success,
            "failed": self.failed,
            "failure_reason": self.failure_reason,
            "last_event": self.last_event,
        }
        return Observation(symbolic=symbolic, grid=self._grid_rows())

    def render_ascii(self) -> str:
        """Render the current grid as ASCII."""
        return "\n".join(self._grid_rows())

    def _move(self, action: Action) -> None:
        delta = {
            Action.UP: (0, -1),
            Action.DOWN: (0, 1),
            Action.LEFT: (-1, 0),
            Action.RIGHT: (1, 0),
        }[action]
        target = (self.agent_position[0] + delta[0], self.agent_position[1] + delta[1])

        if self._moving_obstacle_at(target) is not None:
            self._fail("moving_obstacle_hit_agent")
            return

        if not self._in_bounds(target) or self._is_blocked(target):
            self._record_unique_event("blocked")
            return

        self.agent_position = target
        new_room_id = self._room_id_at(self.agent_position)
        if new_room_id != self._current_room_id and new_room_id is not None:
            self._record_unique_event(f"entered_room:{new_room_id}")
        self._current_room_id = new_room_id
        self._record_unique_event(f"moved:{action.value}")
        if self._lava_at(target) is not None:
            self._fail("stepped_on_lava")

    def _pickup(self) -> None:
        for obj in self._pickup_candidates():
            self.inventory.append(obj.id)
            obj.carried = True
            obj.position = self.agent_position
            obj.on = None
            self._record_unique_event(f"picked_up:{obj.id}")
            return
        self._record_unique_event("pickup_failed")

    def _drop(self) -> None:
        if not self.inventory:
            self._record_unique_event("drop_failed")
            return

        object_id = self.inventory.pop()
        obj = self.objects[object_id]
        table = self._table_at(self.agent_position)
        if table is not None:
            obj.position = table.position
            obj.on = table.id
            obj.carried = False
            self._record_unique_event(f"dropped:{obj.id}:{table.id}")
            return

        if self._is_blocked(self.agent_position, ignore_object_id=obj.id):
            self.inventory.append(object_id)
            self._record_unique_event("drop_failed")
            return

        obj.position = self.agent_position
        obj.on = None
        obj.carried = False
        self._record_unique_event(f"dropped:{obj.id}")

    def _toggle(self) -> None:
        for door in self._adjacent_doors():
            if door.locked:
                if not self._has_matching_key(door):
                    continue
                door.locked = False
                door.open = True
                self._record_unique_event(f"unlocked:{door.id}")
                self._record_unique_event(f"opened:{door.id}")
                return

            door.open = not door.open
            self._record_unique_event(("opened" if door.open else "closed") + f":{door.id}")
            return

        for box in self._adjacent_boxes():
            if bool(box.state.get("open", False)):
                continue
            box.state["open"] = True
            self._reveal_container_contents(box)
            self._record_unique_event(f"opened:{box.id}")
            return

        self._record_unique_event("toggle_failed")

    def _pickup_candidates(self) -> list[ObjectRuntime]:
        candidates: list[ObjectRuntime] = []
        for obj in self.objects.values():
            if obj.carried or obj.hidden or not obj.pickup:
                continue
            if obj.on is not None:
                if self._is_adjacent_or_same(self.agent_position, obj.position):
                    candidates.append(obj)
            elif obj.position == self.agent_position or self._is_adjacent(
                self.agent_position, obj.position
            ):
                candidates.append(obj)
        return sorted(
            candidates, key=lambda obj: (obj.type == EntityType.BOX, obj.type != EntityType.KEY)
        )

    def _adjacent_doors(self) -> list[DoorRuntime]:
        return [
            door
            for door in self.doors.values()
            if self._is_adjacent(self.agent_position, door.position)
        ]

    def _adjacent_boxes(self) -> list[ObjectRuntime]:
        return [
            obj
            for obj in self.objects.values()
            if not obj.carried
            and not obj.hidden
            and obj.type == EntityType.BOX
            and self._is_adjacent(self.agent_position, obj.position)
        ]

    def _has_matching_key(self, door: DoorRuntime) -> bool:
        if door.color is None:
            return True
        for object_id in self.inventory:
            obj = self.objects.get(object_id)
            if obj is not None and obj.type == EntityType.KEY and obj.color == door.color:
                return True
        return False

    def _table_at(self, position: Position) -> ObjectRuntime | None:
        for obj in self.objects.values():
            if obj.type == EntityType.TABLE and not obj.carried and obj.position == position:
                return obj
        return None

    def _moving_obstacle_at(self, position: Position) -> ObjectRuntime | None:
        for obj in self.objects.values():
            if (
                obj.type == EntityType.MOVING_OBSTACLE
                and not obj.carried
                and not obj.hidden
                and obj.position == position
            ):
                return obj
        return None

    def _is_blocked(self, position: Position, ignore_object_id: str | None = None) -> bool:
        if position not in self.base_walkable_positions:
            return True

        door = self._door_at(position)
        if door is not None and not door.open:
            return True

        for obj in self.objects.values():
            if obj.id == ignore_object_id or obj.carried or obj.hidden:
                continue
            if obj.position != position:
                continue
            if obj.type == EntityType.BOX and bool(obj.state.get("open", False)):
                continue
            if obj.type in {
                EntityType.WALL,
                EntityType.TABLE,
                EntityType.BOX,
                EntityType.MOVING_OBSTACLE,
            } or bool(obj.state.get("blocking", False)):
                return True
        return False

    def _compute_base_walkable_positions(self) -> set[Position]:
        if any(obj.type == EntityType.WALL for obj in self.objects.values()):
            blocked = {
                obj.position
                for obj in self.objects.values()
                if obj.type == EntityType.WALL and not obj.carried
            }
            return {
                (x, y)
                for x in range(self.spec.width)
                for y in range(self.spec.height)
                if (x, y) not in blocked
            }

        walkable: set[Position] = set()
        for room in self.spec.rooms:
            x, y, width, height = room.rect
            for py in range(y + 1, y + height - 1):
                for px in range(x + 1, x + width - 1):
                    walkable.add((px, py))
        for door in self.spec.doors:
            walkable.add(door.position)
        return walkable

    def _door_at(self, position: Position) -> DoorRuntime | None:
        for door in self.doors.values():
            if door.position == position:
                return door
        return None

    def _grid_rows(self) -> list[str]:
        grid = [[" " for _ in range(self.spec.width)] for _ in range(self.spec.height)]
        glyphs = {
            "wall": "#",
            "ball": "b",
            "table": "T",
            "can": "c",
            "box": "B",
            "key": "k",
            "goal": "G",
            "switch": "S",
            "lava": "L",
            "water": "W",
            "bridge": "=",
            "moving_obstacle": "M",
            "distractor": "?",
        }

        for room in self.spec.rooms:
            x, y, width, height = room.rect
            for py in range(y, y + height):
                for px in range(x, x + width):
                    if 0 <= px < self.spec.width and 0 <= py < self.spec.height:
                        grid[py][px] = "#"
            for py in range(y + 1, y + height - 1):
                for px in range(x + 1, x + width - 1):
                    grid[py][px] = "."

        for obj in self.objects.values():
            if obj.carried:
                continue
            if obj.hidden:
                continue
            glyph = glyphs.get(obj.type)
            if obj.type == EntityType.BOX and bool(obj.state.get("open", False)):
                glyph = "o"
            if glyph is None:
                obj_def = get_object_def(obj.type)
                glyph = obj_def.render_glyph if obj_def is not None else "?"
            x, y = obj.position
            grid[y][x] = glyph

        for door in self.doors.values():
            x, y = door.position
            grid[y][x] = "D" if door.open else "d"

        ax, ay = self.agent_position
        grid[ay][ax] = "A"
        return ["".join(row) for row in grid]

    def _update_goal_status(self) -> None:
        goal = self._initial_spec.active_goal
        self.success = goal_is_satisfied(self, goal)
        self.done = self.success or self.failed
        if self.success:
            if isinstance(goal, GoalSpec):
                if goal.type == GoalType.GOTO_OBJECT and goal.target is not None:
                    self._record_unique_event(f"reached:{goal.target}")
                if (
                    goal.type == GoalType.PLACE_OBJECT
                    and goal.required_item is not None
                    and goal.target is not None
                ):
                    self._record_unique_event(f"placed:{goal.required_item}:{goal.target}")
            self._record_unique_event("goal_success")

    def _goal_satisfied(self, goal: GoalSpec) -> bool:
        return goal_is_satisfied(self, goal)

    def _step_dynamic_objects(self) -> None:
        moving_objects = sorted(
            (
                obj
                for obj in self.objects.values()
                if obj.type == EntityType.MOVING_OBSTACLE and not obj.carried and not obj.hidden
            ),
            key=lambda obj: obj.id,
        )
        for obj in moving_objects:
            dx, dy = _movement_delta(obj.state)
            if dx == 0 and dy == 0:
                continue

            moved = self._attempt_move_dynamic_object(obj, dx, dy)
            if self.failed:
                return
            if moved:
                continue

            reverse_dx, reverse_dy = -dx, -dy
            obj.state["velocity"] = [reverse_dx, reverse_dy]
            self._attempt_move_dynamic_object(obj, reverse_dx, reverse_dy)
            if self.failed:
                return

    def _attempt_move_dynamic_object(self, obj: ObjectRuntime, dx: int, dy: int) -> bool:
        target = (obj.position[0] + dx, obj.position[1] + dy)
        if target == self.agent_position:
            self._fail("moving_obstacle_hit_agent")
            return False
        if not self._in_bounds(target) or self._is_blocked(target, ignore_object_id=obj.id):
            return False
        obj.position = target
        obj.state["velocity"] = [dx, dy]
        return True

    def _reveal_container_contents(self, container: ObjectRuntime) -> None:
        contained_id = container.contains
        if contained_id is None:
            return
        contained = self.objects.get(contained_id)
        if contained is None:
            return
        contained.hidden = False
        contained.position = container.position
        contained.on = None
        contained.state["hidden"] = False
        self._record_unique_event(f"revealed:{contained.id}")

    def _lava_at(self, position: Position) -> ObjectRuntime | None:
        for obj in self.objects.values():
            if (
                obj.type == EntityType.LAVA
                and not obj.carried
                and not obj.hidden
                and obj.position == position
            ):
                return obj
        return None

    def _fail(self, reason: str) -> None:
        if self.failed:
            return
        self.failed = True
        self.failure_reason = reason
        self.done = True
        self._record_unique_event(f"failure:{reason}")

    def _room_id_at(self, position: Position) -> str | None:
        for room in self.spec.rooms:
            x, y, width, height = room.rect
            if x < position[0] < x + width - 1 and y < position[1] < y + height - 1:
                return room.id
        return None

    def _record_unique_event(self, event: str) -> None:
        if event in self.event_log:
            return
        self.last_event = event
        self.event_log.append(event)

    def _is_adjacent(self, first: Position, second: Position) -> bool:
        return abs(first[0] - second[0]) + abs(first[1] - second[1]) == 1

    def _is_adjacent_or_same(self, first: Position, second: Position) -> bool:
        return first == second or self._is_adjacent(first, second)

    def _in_bounds(self, position: Position) -> bool:
        x, y = position
        return 0 <= x < self.spec.width and 0 <= y < self.spec.height


def _freeze_value(value: object) -> object:
    if isinstance(value, dict):
        return tuple(sorted((key, _freeze_value(nested)) for key, nested in value.items()))
    if isinstance(value, list):
        return tuple(_freeze_value(item) for item in value)
    if isinstance(value, tuple):
        return tuple(_freeze_value(item) for item in value)
    if isinstance(value, set):
        return tuple(sorted(_freeze_value(item) for item in value))
    return value


def _clone_object_runtime(obj: ObjectRuntime) -> ObjectRuntime:
    if not _is_dynamic_object(obj):
        return obj.model_copy(deep=False)

    return ObjectRuntime(
        id=obj.id,
        type=obj.type,
        position=obj.position,
        color=obj.color,
        on=obj.on,
        pickup=obj.pickup,
        carried=obj.carried,
        state=copy.deepcopy(obj.state),
        contains=obj.contains,
        hidden=obj.hidden,
    )


def _is_dynamic_object(obj: ObjectRuntime) -> bool:
    if obj.type in {EntityType.KEY, EntityType.BALL, EntityType.BOX, EntityType.CAN}:
        return True
    if obj.type == EntityType.MOVING_OBSTACLE:
        return True
    if obj.on is not None or obj.contains is not None or obj.hidden:
        return True
    return bool(obj.state)


def _movement_delta(state: dict[str, object]) -> tuple[int, int]:
    velocity = state.get("velocity")
    if isinstance(velocity, (list, tuple)) and len(velocity) == 2:
        dx, dy = velocity
        if isinstance(dx, int) and isinstance(dy, int):
            return dx, dy

    direction = state.get("direction")
    if isinstance(direction, str):
        normalized = direction.strip().lower()
        if normalized == "horizontal":
            return (1, 0)
        if normalized == "vertical":
            return (0, 1)

    return (0, 0)

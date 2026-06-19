"""Gridworld runtime."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from infenv.schema import EntityType, GoalSpec, GoalType, Position, SceneSpec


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
    type: EntityType
    position: Position
    color: str | None = None
    on: str | None = None
    pickup: bool = False
    carried: bool = False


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
        self.event_log: list[str] = []
        self.last_event: str | None = None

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
                pickup=obj.pickup,
                carried=obj.id in self.inventory,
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
        clone.event_log = list(self.event_log)
        clone.last_event = self.last_event
        clone.doors = {door_id: door.model_copy(deep=True) for door_id, door in self.doors.items()}
        clone.objects = {
            object_id: obj.model_copy(deep=True) for object_id, obj in self.objects.items()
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
                )
                for obj in self.objects.values()
            )
        )
        return (
            self.agent_position,
            tuple(self.inventory),
            door_state,
            object_state,
            self.done,
            self.success,
        )

    def step(self, action: Action) -> Observation:
        """Advance the world by one action."""
        if self.done and action != Action.WAIT:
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

        self._update_goal_status()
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
                }
                for object_id, obj in self.objects.items()
            },
            "events": list(self.event_log),
            "step_count": self.step_count,
            "done": self.done,
            "success": self.success,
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

        if not self._in_bounds(target) or self._is_blocked(target):
            self._record_unique_event("blocked")
            return

        self.agent_position = target
        new_room_id = self._room_id_at(self.agent_position)
        if new_room_id != self._current_room_id and new_room_id is not None:
            self._record_unique_event(f"entered_room:{new_room_id}")
        self._current_room_id = new_room_id
        self._record_unique_event(f"moved:{action.value}")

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

        self._record_unique_event("toggle_failed")

    def _pickup_candidates(self) -> list[ObjectRuntime]:
        candidates: list[ObjectRuntime] = []
        for obj in self.objects.values():
            if obj.carried or not obj.pickup:
                continue
            if obj.on is not None:
                if self._is_adjacent_or_same(self.agent_position, obj.position):
                    candidates.append(obj)
            elif obj.position == self.agent_position or self._is_adjacent(
                self.agent_position, obj.position
            ):
                candidates.append(obj)
        return candidates

    def _adjacent_doors(self) -> list[DoorRuntime]:
        return [
            door
            for door in self.doors.values()
            if self._is_adjacent(self.agent_position, door.position)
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

    def _is_blocked(self, position: Position, ignore_object_id: str | None = None) -> bool:
        if position not in self.base_walkable_positions:
            return True

        door = self._door_at(position)
        if door is not None and not door.open:
            return True

        for obj in self.objects.values():
            if obj.id == ignore_object_id or obj.carried:
                continue
            if obj.position != position:
                continue
            if obj.type in {EntityType.WALL, EntityType.TABLE, EntityType.BOX}:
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
            glyph = {
                EntityType.WALL: "#",
                EntityType.TABLE: "T",
                EntityType.CAN: "c",
                EntityType.BOX: "B",
                EntityType.KEY: "k",
                EntityType.GOAL: "G",
                EntityType.SWITCH: "S",
            }.get(obj.type, "?")
            x, y = obj.position
            grid[y][x] = glyph

        for door in self.doors.values():
            x, y = door.position
            grid[y][x] = "D" if door.open else "d"

        ax, ay = self.agent_position
        grid[ay][ax] = "A"
        return ["".join(row) for row in grid]

    def _update_goal_status(self) -> None:
        goal = self.spec.goal
        self.success = self._goal_satisfied(goal)
        self.done = self.success
        if self.success:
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
        if goal.type == GoalType.PICKUP:
            return goal.target in self.inventory

        if goal.type == GoalType.GOTO_OBJECT:
            target = self.objects.get(goal.target or "")
            return target is not None and self._is_adjacent_or_same(
                self.agent_position, target.position
            )

        if goal.type == GoalType.GOTO_POSITION:
            return goal.position == self.agent_position

        if goal.type == GoalType.UNLOCK_DOOR:
            door = self.doors.get(goal.target or "")
            return door is not None and not door.locked

        if goal.type == GoalType.REACH_GOAL:
            target = self.objects.get(goal.target or "")
            return target is not None and target.position == self.agent_position

        if goal.type == GoalType.PLACE_OBJECT:
            item = self.objects.get(goal.required_item or "")
            target = self.objects.get(goal.target or "")
            return (
                item is not None
                and target is not None
                and (item.position == target.position or item.on == target.id)
            )

        return False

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

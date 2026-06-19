"""Scene validation routines."""

from __future__ import annotations

from collections import deque
from typing import Iterable

from pydantic import BaseModel, ConfigDict, Field

from infenv.schema import Color, DoorSpec, EntityType, GoalExpr, GoalType, ObjectSpec, Position
from infenv.schema import SceneSpec


class ValidationCheck(BaseModel):
    """One validation category result."""

    model_config = ConfigDict(extra="forbid")

    name: str
    passed: bool
    messages: list[str] = Field(default_factory=list)


class ValidationReport(BaseModel):
    """Full validation report."""

    model_config = ConfigDict(extra="forbid")

    valid: bool
    checks: list[ValidationCheck]


def validate_scene(spec: SceneSpec) -> ValidationReport:
    """Validate scene schema, bounds, collisions, connectivity, and objective correctness."""
    spec = SceneSpec.model_validate(spec.model_dump())
    checks = [
        _schema_check(spec),
        _bounds_check(spec),
        _collision_check(spec),
        _connectivity_check(spec),
        _objective_check(spec),
    ]
    if spec.goal_expr is not None:
        checks.append(_goal_expr_check(spec))
    return ValidationReport(valid=all(check.passed for check in checks), checks=checks)


def _schema_check(spec: SceneSpec) -> ValidationCheck:
    try:
        SceneSpec.model_validate(spec.model_dump())
    except Exception as exc:  # pragma: no cover - defensive, schema validation already exercised
        return ValidationCheck(name="Schema", passed=False, messages=[str(exc)])
    return ValidationCheck(name="Schema", passed=True, messages=["schema validation passed"])


def _bounds_check(spec: SceneSpec) -> ValidationCheck:
    messages: list[str] = []
    for door in spec.doors:
        if not _in_bounds(door.position, spec):
            messages.append(f"door {door.id} is out of bounds at {door.position}")

    for obj in spec.objects:
        if not _in_bounds(obj.position, spec):
            messages.append(f"object {obj.id} is out of bounds at {obj.position}")

    if not _in_bounds(spec.agent.position, spec):
        messages.append(f"agent is out of bounds at {spec.agent.position}")

    if (
        spec.goal is not None
        and spec.goal.position is not None
        and not _in_bounds(
            spec.goal.position,
            spec,
        )
    ):
        messages.append(f"goal position is out of bounds at {spec.goal.position}")

    return ValidationCheck(
        name="Bounds",
        passed=not messages,
        messages=messages or ["all positions are within map bounds"],
    )


def _collision_check(spec: SceneSpec) -> ValidationCheck:
    messages: list[str] = []
    objects_by_position: dict[Position, list[ObjectSpec]] = {}
    for obj in spec.objects:
        objects_by_position.setdefault(obj.position, []).append(obj)

    door_positions: dict[Position, list[DoorSpec]] = {}
    for door in spec.doors:
        door_positions.setdefault(door.position, []).append(door)

    for position, doors in door_positions.items():
        if len(doors) > 1:
            messages.append(f"multiple doors occupy {position}: {[door.id for door in doors]}")

    if spec.agent.position in _solid_positions(spec):
        messages.append(f"agent overlaps a solid tile at {spec.agent.position}")

    for position, objects in objects_by_position.items():
        if position in door_positions:
            for obj in objects:
                if _object_blocks_movement(obj):
                    messages.append(f"door overlaps solid object {obj.id} at {position}")

        if len(objects) <= 1:
            continue

        if _allowed_overlap(objects):
            continue
        messages.append(f"illegal overlap at {position}: {[obj.id for obj in objects]}")

    return ValidationCheck(
        name="Collision",
        passed=not messages,
        messages=messages or ["collision checks passed"],
    )


def _connectivity_check(spec: SceneSpec) -> ValidationCheck:
    messages: list[str] = []
    reachable_with_current_keys = _reachable_positions(spec, set())

    locked_doors = [door for door in spec.doors if door.locked]
    acquired_colors: set[str] = set()

    for door in locked_doors:
        if door.color is None:
            messages.append(f"locked door {door.id} is missing a color")
            continue

        key_obj = _matching_key(spec, door.color)
        if key_obj is None:
            messages.append(f"missing key for locked door {door.id}")
            continue

        if key_obj.position not in reachable_with_current_keys:
            messages.append(f"key {key_obj.id} is not reachable before door {door.id}")
            continue

        acquired_colors.add(str(door.color))
        reachable_after_key = _reachable_positions(spec, acquired_colors)
        if not _has_reachable_adjacent(reachable_after_key, door.position):
            messages.append(f"door {door.id} is not reachable after collecting key {key_obj.id}")
            continue
        reachable_with_current_keys = reachable_after_key

    goal_messages = _validate_goal_reachability(spec, reachable_with_current_keys, acquired_colors)
    messages.extend(goal_messages)

    return ValidationCheck(
        name="Reachability",
        passed=not messages,
        messages=messages or ["reachability checks passed"],
    )


def _objective_check(spec: SceneSpec) -> ValidationCheck:
    if spec.goal is None:
        return ValidationCheck(
            name="Objective",
            passed=True,
            messages=["goal_expr objective checks passed"],
        )

    messages: list[str] = []
    object_by_id = {obj.id: obj for obj in spec.objects}
    door_by_id = {door.id: door for door in spec.doors}

    if spec.goal.type == GoalType.PICKUP:
        target = object_by_id.get(spec.goal.target or "")
        if target is None:
            messages.append(f"pickup target {spec.goal.target} does not exist")
        elif not target.pickup:
            messages.append(f"pickup target {target.id} is not pickupable")

    elif spec.goal.type == GoalType.UNLOCK_DOOR:
        if spec.goal.target not in door_by_id:
            messages.append(f"unlock_door target {spec.goal.target} is not a door")

    elif spec.goal.type == GoalType.PLACE_OBJECT:
        if spec.goal.required_item not in object_by_id:
            messages.append(f"place_object required item {spec.goal.required_item} does not exist")
        target = object_by_id.get(spec.goal.target or "")
        if target is None:
            messages.append(f"place_object target {spec.goal.target} does not exist")
        elif target.type != EntityType.GOAL:
            messages.append(f"place_object target {target.id} is not a goal zone")

    elif spec.goal.type == GoalType.REACH_GOAL:
        target = object_by_id.get(spec.goal.target or "")
        if target is None:
            messages.append(f"reach_goal target {spec.goal.target} does not exist")
        elif target.type != EntityType.GOAL:
            messages.append(f"reach_goal target {target.id} is not a goal tile")

    elif spec.goal.type == GoalType.GOTO_OBJECT:
        if spec.goal.target not in object_by_id:
            messages.append(f"goto_object target {spec.goal.target} does not exist")

    elif spec.goal.type == GoalType.GOTO_POSITION:
        if spec.goal.position is None:
            messages.append("goto_position goal is missing a position")

    return ValidationCheck(
        name="Objective",
        passed=not messages,
        messages=messages or ["objective checks passed"],
    )


def _validate_goal_reachability(
    spec: SceneSpec,
    reachable_positions: set[Position],
    acquired_colors: set[str],
) -> list[str]:
    if spec.goal is None:
        return []

    messages: list[str] = []
    object_by_id = {obj.id: obj for obj in spec.objects}

    if spec.goal.type == GoalType.PICKUP:
        target = object_by_id.get(spec.goal.target or "")
        if target is None:
            return messages
        if not _pickup_target_reachable(spec, reachable_positions, target):
            messages.append(f"pickup target {target.id} is not reachable")

    elif spec.goal.type == GoalType.REACH_GOAL:
        target = object_by_id.get(spec.goal.target or "")
        if target is not None and target.position not in reachable_positions:
            messages.append(f"goal tile {target.id} is not reachable")

    elif spec.goal.type == GoalType.UNLOCK_DOOR:
        target_door = next((door for door in spec.doors if door.id == spec.goal.target), None)
        if target_door is not None and not _has_reachable_adjacent(
            _reachable_positions(spec, acquired_colors),
            target_door.position,
        ):
            messages.append(f"unlock target door {target_door.id} is not reachable")

    elif spec.goal.type == GoalType.PLACE_OBJECT:
        item = object_by_id.get(spec.goal.required_item or "")
        target = object_by_id.get(spec.goal.target or "")
        if item is not None and item.position not in reachable_positions:
            messages.append(f"place_object item {item.id} is not reachable")
        if target is not None and target.position not in reachable_positions:
            messages.append(f"place_object target {target.id} is not reachable")

    return messages


def _goal_expr_check(spec: SceneSpec) -> ValidationCheck:
    if spec.goal_expr is None:
        return ValidationCheck(
            name="GoalExpr",
            passed=True,
            messages=["no goal_expr configured"],
        )

    messages = _validate_goal_expr_semantics(spec.goal_expr)
    return ValidationCheck(
        name="GoalExpr",
        passed=not messages,
        messages=messages or ["goal_expr checks passed"],
    )


def _reachable_positions(spec: SceneSpec, key_colors: set[str]) -> set[Position]:
    walkable = _walkable_positions(spec, key_colors)
    queue: deque[Position] = deque([spec.agent.position])
    visited: set[Position] = set()

    while queue:
        position = queue.popleft()
        if position in visited or position not in walkable:
            continue
        visited.add(position)
        for neighbor in _neighbors(position):
            if neighbor in walkable and neighbor not in visited:
                queue.append(neighbor)

    return visited


def _walkable_positions(spec: SceneSpec, key_colors: set[str]) -> set[Position]:
    solid_objects = {obj.position for obj in spec.objects if _object_blocks_movement(obj)}
    if any(obj.type == EntityType.WALL for obj in spec.objects):
        walkable = {
            (x, y)
            for x in range(spec.width)
            for y in range(spec.height)
            if (x, y) not in solid_objects
        }
    else:
        walkable = set()
        for room in spec.rooms:
            x, y, width, height = room.rect
            for py in range(y + 1, y + height - 1):
                for px in range(x + 1, x + width - 1):
                    walkable.add((px, py))
        walkable.difference_update(solid_objects)

    for door in spec.doors:
        if not door.locked or (door.color is not None and str(door.color) in key_colors):
            walkable.add(door.position)

    walkable.add(spec.agent.position)
    return walkable


def _solid_positions(spec: SceneSpec) -> set[Position]:
    solid = {obj.position for obj in spec.objects if _object_blocks_movement(obj)}
    solid.update(door.position for door in spec.doors if door.locked)
    return solid


def _allowed_overlap(objects: list[ObjectSpec]) -> bool:
    if len(objects) != 2:
        return False
    first, second = objects
    pair = {first.type, second.type}
    if pair == {EntityType.CAN, EntityType.TABLE}:
        can_obj = first if first.type == EntityType.CAN else second
        table_obj = second if first.type == EntityType.CAN else first
        return can_obj.on == table_obj.id
    if (
        first.type == EntityType.BOX
        and first.contains == second.id
        and first.position == second.position
    ):
        return True
    if (
        second.type == EntityType.BOX
        and second.contains == first.id
        and first.position == second.position
    ):
        return True
    return False


def _matching_key(spec: SceneSpec, color: Color | str) -> ObjectSpec | None:
    color_value = str(color)
    for obj in spec.objects:
        if obj.type == EntityType.KEY and str(obj.color) == color_value:
            return obj
    return None


def _has_reachable_adjacent(reachable_positions: set[Position], target: Position) -> bool:
    return any(neighbor in reachable_positions for neighbor in _neighbors(target))


def _pickup_target_reachable(
    spec: SceneSpec,
    reachable_positions: set[Position],
    target: ObjectSpec,
) -> bool:
    if target.position in reachable_positions:
        return True
    container = _container_for_object(spec, target.id)
    if container is not None and _has_reachable_adjacent(reachable_positions, container.position):
        return True
    return _has_reachable_adjacent(reachable_positions, target.position)


def _neighbors(position: Position) -> Iterable[Position]:
    x, y = position
    yield (x + 1, y)
    yield (x - 1, y)
    yield (x, y + 1)
    yield (x, y - 1)


def _in_bounds(position: Position, spec: SceneSpec) -> bool:
    x, y = position
    return 0 <= x < spec.width and 0 <= y < spec.height


def _object_blocks_movement(obj: ObjectSpec) -> bool:
    if obj.type == EntityType.BOX and bool(obj.state.get("open", False)):
        return False
    if bool(obj.state.get("blocking", False)):
        return True
    return obj.type in {
        EntityType.WALL,
        EntityType.TABLE,
        EntityType.BOX,
        EntityType.MOVING_OBSTACLE,
    }


def _container_for_object(spec: SceneSpec, object_id: str) -> ObjectSpec | None:
    for candidate in spec.objects:
        if candidate.contains == object_id:
            return candidate
    return None


def _validate_goal_expr_semantics(goal_expr: GoalExpr) -> list[str]:
    messages: list[str] = []
    if goal_expr.kind == "predicate" and goal_expr.predicate is None:
        messages.append("predicate goal_expr missing predicate")
    for child in goal_expr.children:
        messages.extend(_validate_goal_expr_semantics(child))
    return messages

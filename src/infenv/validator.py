"""Scene validation routines."""

from __future__ import annotations

from collections import deque
from typing import Iterable

from pydantic import BaseModel, ConfigDict, Field

from infenv.agent import solve_scene
from infenv.registry.colors import is_known_color
from infenv.registry.objects import get_object_def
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
    has_dynamic_obstacles = _has_dynamic_obstacles(spec)
    checks = [
        _schema_check(spec),
        validate_registry(spec),
        _bounds_check(spec),
        _collision_check(spec),
        _connectivity_check(spec, ignore_dynamic_obstacles=has_dynamic_obstacles),
        _objective_check(spec),
        _solvability_check(spec),
    ]
    if spec.goal_expr is not None:
        checks.append(validate_goal_expr(spec))
    return ValidationReport(valid=all(check.passed for check in checks), checks=checks)


def validate_registry(spec: SceneSpec) -> ValidationCheck:
    """Validate registered object types and preferred color normalization."""
    messages: list[str] = []
    passed = True

    for door in spec.doors:
        if door.color is not None and not is_known_color(door.color):
            messages.append(f"custom color preserved for door {door.id}: {door.color}")

    for obj in spec.objects:
        obj_def = get_object_def(obj.type)
        if obj_def is None:
            messages.append(f"unknown object registry type: {obj.type}")
            passed = False
        elif obj.color is not None and not is_known_color(obj.color):
            messages.append(f"custom color preserved for object {obj.id}: {obj.color}")

    return ValidationCheck(
        name="Registry",
        passed=passed,
        messages=messages or ["registry checks passed"],
    )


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


def _connectivity_check(
    spec: SceneSpec,
    *,
    ignore_dynamic_obstacles: bool = False,
) -> ValidationCheck:
    messages: list[str] = []
    reachable_with_current_keys = _reachable_positions(
        spec,
        set(),
        ignore_dynamic_obstacles=ignore_dynamic_obstacles,
    )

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
        reachable_after_key = _reachable_positions(
            spec,
            acquired_colors,
            ignore_dynamic_obstacles=ignore_dynamic_obstacles,
        )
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


def validate_goal_expr(spec: SceneSpec) -> ValidationCheck:
    """Validate the active goal expression and its references."""
    if spec.goal_expr is None:
        return ValidationCheck(name="GoalExpr", passed=True, messages=["no goal_expr configured"])

    messages = _validate_goal_expr_semantics(spec, spec.goal_expr)
    return ValidationCheck(
        name="GoalExpr",
        passed=not messages,
        messages=messages or ["goal_expr checks passed"],
    )


def _solvability_check(spec: SceneSpec) -> ValidationCheck:
    if _has_large_wall_maze(spec):
        return ValidationCheck(
            name="Solvability",
            passed=True,
            messages=["solver skipped for large wall maze scenes"],
        )
    if _has_unsupported_solver_mechanics(spec):
        if _has_dynamic_obstacles(spec):
            return ValidationCheck(
                name="Solvability",
                passed=True,
                messages=["dynamic obstacles validated conservatively"],
            )
        return ValidationCheck(
            name="Solvability",
            passed=True,
            messages=["solver skipped for container scenes"],
        )

    solve_result = solve_scene(spec)
    if solve_result.success:
        return ValidationCheck(
            name="Solvability",
            passed=True,
            messages=["symbolic solver found a plan"],
        )

    return ValidationCheck(
        name="Solvability",
        passed=False,
        messages=[solve_result.failure_reason or "symbolic solver failed to find a plan"],
    )


def _reachable_positions(
    spec: SceneSpec,
    key_colors: set[str],
    *,
    ignore_dynamic_obstacles: bool = False,
) -> set[Position]:
    walkable = _walkable_positions(
        spec,
        key_colors,
        ignore_dynamic_obstacles=ignore_dynamic_obstacles,
    )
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


def _walkable_positions(
    spec: SceneSpec,
    key_colors: set[str],
    *,
    ignore_dynamic_obstacles: bool = False,
) -> set[Position]:
    solid_objects = {
        obj.position
        for obj in spec.objects
        if _object_blocks_movement(obj, ignore_dynamic_obstacles=ignore_dynamic_obstacles)
    }
    dangerous_positions = _dangerous_positions(spec)
    if any(obj.type == EntityType.WALL for obj in spec.objects):
        walkable = {
            (x, y)
            for x in range(spec.width)
            for y in range(spec.height)
            if (x, y) not in solid_objects and (x, y) not in dangerous_positions
        }
    else:
        walkable = set()
        for room in spec.rooms:
            x, y, width, height = room.rect
            for py in range(y + 1, y + height - 1):
                for px in range(x + 1, x + width - 1):
                    walkable.add((px, py))
        walkable.difference_update(solid_objects)
        walkable.difference_update(dangerous_positions)

    for door in spec.doors:
        if not door.locked or (door.color is not None and str(door.color) in key_colors):
            walkable.add(door.position)

    walkable.add(spec.agent.position)
    return walkable


def _solid_positions(
    spec: SceneSpec,
    *,
    ignore_dynamic_obstacles: bool = False,
) -> set[Position]:
    solid = {
        obj.position
        for obj in spec.objects
        if _object_blocks_movement(obj, ignore_dynamic_obstacles=ignore_dynamic_obstacles)
    }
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
    if pair == {EntityType.BRIDGE, EntityType.LAVA}:
        return True
    if pair == {EntityType.BRIDGE, EntityType.WATER}:
        return True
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


def _object_blocks_movement(
    obj: ObjectSpec,
    *,
    ignore_dynamic_obstacles: bool = False,
) -> bool:
    if ignore_dynamic_obstacles and obj.type == EntityType.MOVING_OBSTACLE:
        return False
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


def _has_dynamic_obstacles(spec: SceneSpec) -> bool:
    return any(obj.type == EntityType.MOVING_OBSTACLE for obj in spec.objects)


def _has_unsupported_solver_mechanics(spec: SceneSpec) -> bool:
    return _has_dynamic_obstacles(spec) or any(obj.contains is not None for obj in spec.objects)


def _has_large_wall_maze(spec: SceneSpec) -> bool:
    wall_count = sum(1 for obj in spec.objects if obj.type == EntityType.WALL)
    return wall_count >= 100


def _dangerous_positions(spec: SceneSpec) -> set[Position]:
    return {
        obj.position
        for obj in spec.objects
        if obj.type in {EntityType.LAVA, EntityType.WATER}
        and not bool(obj.state.get("safe", False))
    }


def _validate_goal_expr_semantics(spec: SceneSpec, goal_expr: GoalExpr) -> list[str]:
    messages: list[str] = []
    if goal_expr.kind == "predicate" and goal_expr.predicate is None:
        messages.append("predicate goal_expr missing predicate")
    if goal_expr.kind == "predicate" and goal_expr.predicate is not None:
        messages.extend(_validate_goal_predicate(spec, goal_expr.predicate, goal_expr.args))
    for child in goal_expr.children:
        messages.extend(_validate_goal_expr_semantics(spec, child))
    return messages


def _validate_goal_predicate(spec: SceneSpec, predicate: str, args: dict[str, object]) -> list[str]:
    messages: list[str] = []
    normalized = predicate.strip().lower()
    object_by_id = {obj.id: obj for obj in spec.objects}
    door_by_id = {door.id: door for door in spec.doors}

    if normalized in {"has", "picked_up"}:
        target_id = _first_reference_value(args, "object", "target", "item", "required_item", "cue")
        target = object_by_id.get(target_id or "")
        if target is None:
            messages.append(f"{normalized} target {target_id} does not exist")
        elif not target.pickup:
            messages.append(f"{normalized} target {target.id} is not pickupable")
        return messages

    if normalized == "open":
        target_id = _first_reference_value(args, "object", "target", "door")
        target = object_by_id.get(target_id or "") or door_by_id.get(target_id or "")
        if target is None:
            messages.append(f"open target {target_id} does not exist")
            return messages
        target_type = getattr(target, "type", None)
        obj_def = get_object_def(str(target_type) if target_type is not None else "")
        if target_type not in {EntityType.DOOR, EntityType.BOX} and not (
            obj_def is not None and (obj_def.openable or obj_def.container)
        ):
            messages.append(f"open target {getattr(target, 'id', target_id)} is not openable")
        return messages

    if normalized == "unlocked":
        target_id = _first_reference_value(args, "object", "target", "door")
        target = door_by_id.get(target_id or "")
        if target is None:
            messages.append(f"unlocked target {target_id} does not exist")
        return messages

    if normalized in {"reached", "at", "adjacent"}:
        target_id = _first_reference_value(args, "object", "target", "item", "door")
        if target_id is None and "position" in args:
            position = _coerce_position(args.get("position"))
            if position is None:
                messages.append("goal expression position must be a pair of integers")
            elif not _in_bounds(position, spec):
                messages.append(f"goal expression position {position} is out of bounds")
            return messages
        target = object_by_id.get(target_id or "") or door_by_id.get(target_id or "")
        if target is None:
            messages.append(f"{normalized} target {target_id} does not exist")
        return messages

    if normalized == "object_near":
        source_id = _first_reference_value(args, "object", "source", "item", "cue")
        target_id = _first_reference_value(args, "target", "door")
        source = object_by_id.get(source_id or "") or door_by_id.get(source_id or "")
        target = object_by_id.get(target_id or "") or door_by_id.get(target_id or "")
        if source is None:
            messages.append(f"object_near source {source_id} does not exist")
        if target is None:
            messages.append(f"object_near target {target_id} does not exist")
        return messages

    if normalized == "object_on":
        source_id = _first_reference_value(args, "object", "source", "item", "cue")
        target_id = _first_reference_value(args, "target", "door", "cue")
        source = object_by_id.get(source_id or "") or door_by_id.get(source_id or "")
        target = object_by_id.get(target_id or "") or door_by_id.get(target_id or "")
        if source is None:
            messages.append(f"object_on source {source_id} does not exist")
        elif not getattr(source, "pickup", False):
            messages.append(
                f"object_on source {getattr(source, 'id', source_id)} is not pickupable"
            )
        if target is None:
            messages.append(f"object_on target {target_id} does not exist")
        return messages

    if normalized == "avoid":
        references = _extract_reference_values(args)
        if not references:
            messages.append("avoid goal expression requires at least one reference")
        for reference in references:
            if reference not in object_by_id and reference not in door_by_id:
                messages.append(f"avoid target {reference} does not exist")
        return messages

    return messages


def _first_reference_value(args: dict[str, object], *keys: str) -> str | None:
    for key in keys:
        value = args.get(key)
        if isinstance(value, str):
            return value
    return None


def _extract_reference_values(value: object) -> set[str]:
    if isinstance(value, str):
        return {value}
    if isinstance(value, dict):
        references: set[str] = set()
        for nested_value in value.values():
            references.update(_extract_reference_values(nested_value))
        return references
    if isinstance(value, (list, tuple, set)):
        references: set[str] = set()
        for item in value:
            references.update(_extract_reference_values(item))
        return references
    return set()


def _coerce_position(value: object | None) -> Position | None:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        x, y = value
        if isinstance(x, int) and isinstance(y, int):
            return (x, y)
    return None


def _positions_near(first: Position | None, second: Position | None) -> bool:
    if first is None or second is None:
        return False
    return abs(first[0] - second[0]) + abs(first[1] - second[1]) <= 1

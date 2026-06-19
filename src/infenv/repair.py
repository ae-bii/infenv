"""Generation repair loop for invalid scene specs."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Protocol

from infenv.registry.colors import DEFAULT_COLORS
from infenv.registry.objects import OBJECT_DEFS
from infenv.schema import EntityType, GoalType, ObjectSpec, SceneSpec
from infenv.validator import ValidationCheck
from infenv.validator import ValidationReport


class SceneGenerator(Protocol):
    """Callable interface for scene generators."""

    def __call__(self, prompt: str, repair_context: str | None = None) -> SceneSpec: ...


class SceneValidator(Protocol):
    """Callable interface for scene validators."""

    def __call__(self, spec: SceneSpec) -> ValidationReport: ...


def generate_with_repair(
    prompt: str,
    generator: SceneGenerator | Any,
    validator: SceneValidator | Any,
    max_attempts: int = 3,
    save_dir: str | Path | None = None,
) -> SceneSpec:
    """Generate a scene spec and retry with validator feedback until valid."""
    output_dir = Path(save_dir) if save_dir is not None else None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    repair_context: str | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            spec = _coerce_scene_spec(_invoke_generator(generator, prompt, repair_context))
        except Exception as exc:
            repair_context = _build_generator_context(exc)
            continue
        report = _validate_scene(validator, spec)
        if report.valid:
            return spec

        _save_attempt(output_dir, attempt, spec, report)
        repair_context = _build_repair_context(report)

        repaired_spec = _repair_scene_spec(spec, report)
        if repaired_spec.model_dump() != spec.model_dump():
            repaired_report = _validate_scene(validator, repaired_spec)
            if repaired_report.valid:
                return repaired_spec
            _save_attempt(output_dir, attempt, repaired_spec, repaired_report, suffix="repaired")
            repair_context = _build_repair_context(repaired_report)

    messages = [
        "scene generation failed after repair attempts",
        repair_context or "no validator feedback was collected",
    ]
    raise ValueError(" | ".join(messages))


def _invoke_generator(
    generator: SceneGenerator | Any,
    prompt: str,
    repair_context: str | None,
) -> SceneSpec:
    if repair_context is None:
        return generator(prompt)
    try:
        return generator(prompt, repair_context=repair_context)
    except TypeError:
        try:
            return generator(prompt, repair_context)
        except TypeError:
            return generator(prompt)


def _validate_scene(validator: SceneValidator | Any, spec: SceneSpec) -> ValidationReport:
    try:
        report = validator(spec)
    except Exception as exc:
        return ValidationReport(
            valid=False,
            checks=[
                ValidationCheck(
                    name="Validator",
                    passed=False,
                    messages=[str(exc)],
                )
            ],
        )

    if isinstance(report, ValidationReport):
        return report

    if hasattr(report, "model_dump"):
        return ValidationReport.model_validate(report.model_dump())

    if isinstance(report, dict):
        return ValidationReport.model_validate(report)

    msg = f"unsupported validation report type: {type(report)!r}"
    raise TypeError(msg)


def _coerce_scene_spec(candidate: SceneSpec | dict[str, object] | Any) -> SceneSpec:
    if isinstance(candidate, SceneSpec):
        return candidate
    if isinstance(candidate, dict):
        return SceneSpec.model_validate(candidate)
    if hasattr(candidate, "model_dump"):
        return SceneSpec.model_validate(candidate.model_dump())
    msg = f"unsupported generated scene type: {type(candidate)!r}"
    raise TypeError(msg)


def _build_repair_context(report: ValidationReport) -> str:
    messages = [
        "The following SceneSpec is invalid.",
        "Validator errors:",
    ]
    for check in report.checks:
        if check.passed:
            continue
        for message in check.messages:
            messages.append(f"- {message}")
    messages.extend(
        [
            "Repair the JSON SceneSpec.",
            "Do not change the user's requested task unless necessary.",
            "Return only valid JSON.",
        ]
    )
    return "\n".join(messages)


def _build_generator_context(exc: Exception) -> str:
    return "\n".join(
        [
            "The previous SceneSpec generator failed before validation.",
            f"Error: {exc}",
            "Repair the JSON SceneSpec.",
            "Do not change the user's requested task unless necessary.",
            "Return only valid JSON.",
        ]
    )


def _save_attempt(
    output_dir: Path | None,
    attempt: int,
    spec: SceneSpec,
    report: ValidationReport,
    *,
    suffix: str = "",
) -> None:
    if output_dir is None:
        return

    stem = f"attempt_{attempt:02d}"
    if suffix:
        stem = f"{stem}_{suffix}"

    (output_dir / f"{stem}_spec.json").write_text(
        spec.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / f"{stem}_report.json").write_text(
        report.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )


def _repair_scene_spec(spec: SceneSpec, report: ValidationReport) -> SceneSpec:
    repaired = spec.model_copy(deep=True)

    for check in report.checks:
        for message in check.messages:
            if match := re.search(r"goal references unknown target: ([^\[]+)", message):
                _repair_goal_target(repaired, match.group(1).strip())
            elif match := re.search(r"goal references unknown required item: ([^\[]+)", message):
                _repair_goal_required_item(repaired, match.group(1).strip())
            elif match := re.search(r"missing key for locked door (\S+)", message):
                _rehome_matching_key(repaired, match.group(1))
            elif match := re.search(r"key (\S+) is not reachable before door (\S+)", message):
                _move_object_to_free_position(repaired, match.group(1))
            elif match := re.search(
                r"door (\S+) is not reachable after collecting key (\S+)", message
            ):
                _rehome_matching_key(repaired, match.group(2))
            elif match := re.search(
                r"(pickup target|goal tile|place_object item|place_object target|object) (\S+)",
                message,
            ):
                object_id = match.group(2)
                _move_object_to_free_position(repaired, object_id)
            elif "goal position is out of bounds" in message:
                goal = repaired.goal
                if goal is not None and goal.position is not None:
                    goal.position = _first_free_position(repaired)

    return repaired


def _repair_goal_target(spec: SceneSpec, target_text: str) -> None:
    goal = spec.goal
    if goal is None:
        return
    normalized_target = _normalize_reference_text(target_text)
    goal_type = str(goal.type).strip().lower()
    color = _extract_color(normalized_target)

    if goal_type in {GoalType.REACH_GOAL.value, GoalType.PLACE_OBJECT.value}:
        goal_object = _first_object_id(spec, EntityType.GOAL.value, color=color)
        if goal_object is not None:
            goal.target = goal_object
            return

    if goal_type == GoalType.UNLOCK_DOOR.value:
        door_id = _first_door_id(spec, color=color)
        if door_id is not None:
            goal.target = door_id
            return

    object_type = _infer_object_type(normalized_target)
    if object_type is not None:
        object_id = _first_object_id(spec, object_type, color=color)
        if object_id is not None:
            goal.target = object_id
            return

    if color is not None and goal_type not in {
        GoalType.REACH_GOAL.value,
        GoalType.PLACE_OBJECT.value,
    }:
        object_id = _first_object_id_by_color(spec, color)
        if object_id is not None:
            goal.target = object_id
            return

    if "door" in normalized_target:
        door_id = _first_door_id(spec)
        if door_id is not None:
            goal.target = door_id


def _repair_goal_required_item(spec: SceneSpec, item_text: str) -> None:
    goal = spec.goal
    if goal is None:
        return
    resolved_item = _resolve_object_reference(spec, item_text)
    if resolved_item is not None:
        goal.required_item = resolved_item


def _resolve_object_reference(spec: SceneSpec, reference: str) -> str | None:
    if _reference_is_known(spec, reference):
        return reference

    normalized_reference = _normalize_reference_text(reference)
    color = _extract_color(normalized_reference)
    object_type = _infer_object_type(normalized_reference)
    if object_type is not None:
        resolved = _first_object_id(spec, object_type, color=color)
        if resolved is not None:
            return resolved

    if color is not None:
        return _first_object_id_by_color(spec, color)

    return None


def _reference_is_known(spec: SceneSpec, reference: str) -> bool:
    known_ids = {obj.id for obj in spec.objects} | {door.id for door in spec.doors}
    return reference in known_ids


def _first_object_id(
    spec: SceneSpec,
    object_type: str,
    *,
    color: str | None = None,
) -> str | None:
    for candidate in spec.objects:
        if str(candidate.type) != object_type:
            continue
        if color is not None and str(candidate.color) != color:
            continue
        return candidate.id
    return None


def _first_object_id_by_color(spec: SceneSpec, color: str) -> str | None:
    for candidate in spec.objects:
        if str(candidate.color) != color:
            continue
        return candidate.id
    return None


def _first_door_id(spec: SceneSpec, *, color: str | None = None) -> str | None:
    for candidate in spec.doors:
        if color is not None and str(candidate.color) != color:
            continue
        return candidate.id
    return None


def _infer_object_type(reference: str) -> str | None:
    normalized_reference = _normalize_reference_text(reference)
    for object_type in tuple(str(key) for key in OBJECT_DEFS.keys()):
        normalized_object_type: str = object_type.replace("_", " ")
        if re.search(rf"\b{re.escape(normalized_object_type)}\b", normalized_reference):
            return object_type
    if re.search(r"\bcup\b", reference):
        return "can"
    return None


def _extract_color(reference: str) -> str | None:
    for color in DEFAULT_COLORS:
        if re.search(rf"\b{color}\b", reference):
            return color
    return None


def _normalize_reference_text(reference: str) -> str:
    return re.sub(r"\s+", " ", reference.replace("_", " ").replace("-", " ").strip().lower())


def _rehome_matching_key(spec: SceneSpec, door_id: str) -> None:
    door = next((candidate for candidate in spec.doors if candidate.id == door_id), None)
    if door is None or door.color is None:
        return

    key = next(
        (
            candidate
            for candidate in spec.objects
            if candidate.type == EntityType.KEY and str(candidate.color) == str(door.color)
        ),
        None,
    )
    if key is None:
        key = ObjectSpec(
            id=f"key_{door.color}_repair",
            type=EntityType.KEY,
            position=spec.agent.position,
            color=door.color,
            pickup=True,
        )
        spec.objects.append(key)
        return

    key.position = _first_free_position(spec)
    key.pickup = True


def _move_object_to_free_position(spec: SceneSpec, object_id: str) -> None:
    obj = next((candidate for candidate in spec.objects if candidate.id == object_id), None)
    if obj is None:
        return

    obj.position = _first_free_position(spec)
    if obj.type == EntityType.KEY:
        obj.pickup = True


def _first_free_position(spec: SceneSpec) -> tuple[int, int]:
    occupied = {
        obj.position
        for obj in spec.objects
        if obj.type in {EntityType.WALL, EntityType.TABLE, EntityType.BOX}
    }
    occupied.update(door.position for door in spec.doors)
    occupied.add(spec.agent.position)

    for room in spec.rooms:
        x, y, width, height = room.rect
        for py in range(y + 1, y + height - 1):
            for px in range(x + 1, x + width - 1):
                position = (px, py)
                if position not in occupied:
                    return position

    for y in range(spec.height):
        for x in range(spec.width):
            position = (x, y)
            if position not in occupied:
                return position

    return spec.agent.position

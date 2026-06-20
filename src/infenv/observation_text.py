"""Convert MiniGrid observations to compact text for the navigator."""

from __future__ import annotations

from typing import Any

from infenv.actions import VALID_ACTION_NAMES

_DIRECTION_NAMES = {
    0: "east",
    1: "south",
    2: "west",
    3: "north",
}


def make_text_observation(
    obs: Any,
    info: dict[str, Any],
    *,
    last_action: str | None = None,
    last_reward: float | None = None,
    step: int | None = None,
) -> str:
    """Render a compact textual summary from an observation and info payload."""

    mission = info.get("mission", "")
    env_id = info.get("env_id", "")
    template = info.get("template", "")

    parts = [
        f"Mission: {mission}",
        f"Environment: {env_id}",
        f"Template: {template}",
    ]

    if step is not None:
        parts.append(f"Step: {step}")
    if last_action is not None:
        parts.append(f"Last action: {last_action}")
    if last_reward is not None:
        parts.append(f"Last reward: {last_reward}")

    agent_position = _as_position(info.get("agent_position"))
    front_position = _as_position(info.get("front_position"))
    direction = _as_direction(info.get("direction"))
    carrying = info.get("carrying")
    inventory = info.get("inventory", [])
    front_cell = info.get("front_cell")

    if agent_position is not None:
        parts.append(f"Agent position: {agent_position}")
    if direction is not None:
        parts.append(f"Direction: {direction} ({_DIRECTION_NAMES.get(direction, 'unknown')})")
        parts.append("Direction mapping: 0=east, 1=south, 2=west, 3=north")
    if front_position is not None:
        parts.append(f"Front position: {front_position}")
    if front_cell is not None:
        parts.append(f"Front cell: {_format_cell(front_cell)}")
    if carrying is not None:
        parts.append(f"Carrying: {carrying}")
    if inventory:
        parts.append(f"Inventory: {', '.join(str(item) for item in inventory)}")
    else:
        parts.append("Inventory: empty")

    task = info.get("task")
    task_lines = _summarize_task(task)
    if task_lines:
        parts.append("")
        parts.append("Task:")
        parts.extend(task_lines)

    grid_objects = info.get("grid_objects", [])
    if grid_objects:
        parts.append("")
        parts.append("Visible objects:")
        for obj in grid_objects[:24]:
            parts.append(f"- {_format_grid_object(obj)}")

    parts.append("")
    parts.append("Observation summary:")

    if isinstance(obs, dict):
        if "mission" in obs:
            parts.append(f"- Env mission: {obs['mission']}")
        if "direction" in obs:
            parts.append(f"- Direction index: {obs['direction']}")
        if "image" in obs:
            image = obs["image"]
            shape = getattr(image, "shape", None)
            parts.append(f"- Image observation shape: {shape}")
    else:
        shape = getattr(obs, "shape", None)
        parts.append(f"- Raw observation type: {type(obs).__name__}")
        if shape is not None:
            parts.append(f"- Raw observation shape: {shape}")

    parts.append("")
    parts.append("Valid actions:")
    parts.append(", ".join(VALID_ACTION_NAMES))

    return "\n".join(parts)


def make_navigator_prompt(
    obs: Any,
    info: dict[str, Any],
    *,
    last_action: str | None = None,
    last_reward: float | None = None,
    step: int | None = None,
    detail_level: str = "full_compact",
) -> str:
    """Render a compact state summary for the navigator LLM."""

    del obs
    detail_level = _normalize_detail_level(detail_level)

    mission = info.get("mission", "")
    env_id = info.get("env_id", "")
    template = info.get("template", "")

    parts = [
        f"Mission: {mission}",
        f"Environment: {env_id}",
        f"Template: {template}",
    ]

    if step is not None:
        parts.append(f"Step: {step}")
    if last_action is not None:
        parts.append(f"Last action: {last_action}")
    if last_reward is not None:
        parts.append(f"Last reward: {last_reward}")

    agent_position = _as_position(info.get("agent_position"))
    front_position = _as_position(info.get("front_position"))
    direction = _as_direction(info.get("direction"))
    carrying = info.get("carrying")
    inventory = info.get("inventory", [])
    front_cell = info.get("front_cell")

    if agent_position is not None:
        parts.append(f"Agent position: {agent_position}")
    if direction is not None:
        parts.append(f"Direction: {direction} ({_DIRECTION_NAMES.get(direction, 'unknown')})")
        parts.append("Direction mapping: 0=east, 1=south, 2=west, 3=north")
    if front_position is not None:
        parts.append(f"Front position: {front_position}")
    if front_cell is not None:
        parts.append(f"Front cell: {_format_cell(front_cell)}")
    if carrying is not None:
        parts.append(f"Carrying: {carrying}")
    if inventory:
        parts.append(f"Inventory: {', '.join(str(item) for item in inventory)}")
    else:
        parts.append("Inventory: empty")

    task = info.get("task")
    task_lines = _summarize_task(task, detail_level=detail_level)
    if task_lines:
        parts.append("")
        parts.append("Task:")
        parts.extend(task_lines)

    if template == "memory" and detail_level in {"reduced", "minimal"}:
        parts.append("")
        parts.append("Memory hint:")
        parts.append("- focus on the remembered cue and the matching target object")

    object_lines = _summarize_navigation_objects(
        info.get("grid_objects", []),
        agent_position=agent_position,
        limit=_navigator_object_limit(template, detail_level),
    )
    if object_lines:
        parts.append("")
        parts.append("Memory candidates:" if template == "memory" else "Relevant objects:")
        parts.extend(object_lines)

    parts.append("")
    parts.append("Valid actions:")
    parts.append(", ".join(VALID_ACTION_NAMES))

    return "\n".join(parts)


def _as_position(value: Any) -> tuple[int, int] | None:
    if isinstance(value, tuple) and len(value) == 2:
        return int(value[0]), int(value[1])
    if isinstance(value, list) and len(value) == 2:
        return int(value[0]), int(value[1])
    return None


def _as_direction(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value) % 4
    except (TypeError, ValueError):
        return None


def _format_cell(cell: Any) -> str:
    if not isinstance(cell, dict):
        return str(cell)
    cell_type = cell.get("type", "unknown")
    color = cell.get("color")
    open_state = cell.get("is_open")
    locked_state = cell.get("is_locked")
    pickup_state = cell.get("can_pickup")
    return (
        f"type={cell_type} color={color} open={open_state} "
        f"locked={locked_state} pickup={pickup_state}"
    )


def _format_grid_object(obj: Any) -> str:
    if not isinstance(obj, dict):
        return str(obj)
    bits = [
        f"{obj.get('type', 'unknown')} at ({obj.get('x')}, {obj.get('y')})",
    ]
    if obj.get("color") is not None:
        bits.append(f"color={obj['color']}")
    bits.append(f"open={obj.get('is_open', False)}")
    bits.append(f"locked={obj.get('is_locked', False)}")
    bits.append(f"pickup={obj.get('can_pickup', False)}")
    return " ".join(bits)


def _normalize_detail_level(detail_level: str) -> str:
    lowered = detail_level.strip().lower()
    if lowered not in {"full_compact", "reduced", "minimal"}:
        return "full_compact"
    return lowered


def _navigator_object_limit(template: str, detail_level: str) -> int:
    if detail_level == "minimal":
        return 3 if template == "memory" else 4
    if detail_level == "reduced":
        return 4 if template == "memory" else 6
    return 6 if template == "memory" else 10


def _summarize_navigation_objects(
    grid_objects: Any,
    *,
    agent_position: tuple[int, int] | None,
    limit: int = 10,
) -> list[str]:
    if not isinstance(grid_objects, list):
        return []

    priority = {
        "key": 0,
        "door": 1,
        "goal": 2,
        "ball": 3,
        "box": 4,
        "lava": 5,
    }
    ranked: list[tuple[int, int, str]] = []

    for obj in grid_objects:
        if not isinstance(obj, dict):
            continue
        obj_type = str(obj.get("type", "unknown"))
        if obj_type == "wall":
            continue
        x = obj.get("x")
        y = obj.get("y")
        if not isinstance(x, int) or not isinstance(y, int):
            continue

        label_bits = [f"- {obj_type} at ({x}, {y})"]
        color = obj.get("color")
        if color is not None:
            label_bits.append(f"color={color}")
        if obj_type == "door":
            label_bits.append(f"open={obj.get('is_open', False)}")
            label_bits.append(f"locked={obj.get('is_locked', False)}")
        elif obj.get("can_pickup", False):
            label_bits.append("pickup=True")

        if agent_position is None:
            distance = 0
        else:
            distance = abs(x - agent_position[0]) + abs(y - agent_position[1])
        ranked.append((priority.get(obj_type, 99), distance, " ".join(label_bits)))

    ranked.sort(key=lambda item: (item[0], item[1], item[2]))
    return [label for _, _, label in ranked[:limit]]


def _summarize_task(task: Any, *, detail_level: str = "full_compact") -> list[str]:
    if not isinstance(task, dict):
        return []

    detail_level = _normalize_detail_level(detail_level)
    lines: list[str] = []
    template = task.get("template")
    if template is not None:
        lines.append(f"- template: {template}")

    goal = task.get("goal")
    if isinstance(goal, dict):
        goal_bits: list[str] = []
        if goal.get("kind") is not None:
            goal_bits.append(f"kind={goal['kind']}")
        if goal.get("target") is not None:
            goal_bits.append(f"target={goal['target']}")
        if goal.get("object_type") is not None:
            goal_bits.append(f"object_type={goal['object_type']}")
        if goal.get("text") is not None:
            goal_bits.append(f"text={goal['text']}")
        if goal_bits:
            lines.append(f"- goal: {'; '.join(goal_bits)}")
        steps = goal.get("steps")
        if detail_level == "full_compact" and isinstance(steps, list) and steps:
            lines.append("- goal steps:")
            for index, step in enumerate(steps[:8], start=1):
                if isinstance(step, dict):
                    step_bits = [f"{step.get('kind', 'goal')}"]
                    if step.get("target") is not None:
                        step_bits.append(f"target={step['target']}")
                    if step.get("object_type") is not None:
                        step_bits.append(f"object_type={step['object_type']}")
                    lines.append(f"  {index}. {'; '.join(step_bits)}")
                else:
                    lines.append(f"  {index}. {step}")
        elif detail_level == "reduced" and isinstance(steps, list) and steps:
            lines.append(f"- goal steps: {len(steps)} step sequence")
            first_step = steps[0]
            if isinstance(first_step, dict):
                step_bits = [f"{first_step.get('kind', 'goal')}"]
                if first_step.get("target") is not None:
                    step_bits.append(f"target={first_step['target']}")
                if first_step.get("object_type") is not None:
                    step_bits.append(f"object_type={first_step['object_type']}")
                lines.append(f"  1. {'; '.join(step_bits)}")
            else:
                lines.append(f"  1. {first_step}")
    elif goal is not None:
        lines.append(f"- goal: {goal}")

    if detail_level == "minimal" and len(lines) > 2:
        return lines[:2]

    return lines

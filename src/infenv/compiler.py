"""Compile TaskSpec objects into concrete MiniGrid environment specs."""

from __future__ import annotations

import re
from typing import Literal

from infenv.catalog import get_template
from infenv.catalog import normalize_template_name
from infenv.specs import CustomSceneSpec
from infenv.specs import GoalSpec
from infenv.specs import ResolvedEnvSpec
from infenv.specs import SceneObjectSpec
from infenv.specs import TaskSpec


def compile_task(task: TaskSpec) -> ResolvedEnvSpec:
    """Turn a semantic task into a concrete MiniGrid env specification."""

    if task.backend != "minigrid":
        raise ValueError(f"unsupported backend: {task.backend}")

    canonical_template = normalize_template_name(task.template)
    if canonical_template != task.template:
        task = task.model_copy(update={"template": canonical_template})

    requested_width, requested_height = extract_requested_dimensions(task.prompt)
    if requested_width is None and requested_height is None:
        requested_width = task.width
        requested_height = task.height
        if requested_width is None and requested_height is None and task.size is not None:
            requested_width = task.size
            requested_height = task.size

    if requested_width is not None or requested_height is not None:
        if requested_width is not None and requested_height is None:
            requested_height = requested_width
        if requested_height is not None and requested_width is None:
            requested_width = requested_height

        size = requested_width if requested_width == requested_height else None
        task = task.model_copy(
            update={
                "width": requested_width,
                "height": requested_height,
                "size": size,
            }
        )

    if len(_task_features(task)) > 1 and task.template != "custom":
        task = task.model_copy(
            update={
                "template": "custom",
                "use_custom_layout": True,
                "custom_layout_hint": task.prompt,
            }
        )
    elif task.template == "empty" and task.env_id is None:
        repaired_template = _single_feature_template(task)
        if repaired_template is not None:
            task = task.model_copy(update={"template": repaired_template})

    if task.template == "custom" or task.use_custom_layout or task.scene is not None:
        scene = task.scene or build_custom_scene(task)
        task = _with_custom_goal_metadata(task)
        return ResolvedEnvSpec(
            backend="minigrid",
            env_id="MiniGrid-Custom-v0",
            kwargs={},
            template="custom",
            mission=task.mission,
            seed=task.seed,
            render_mode="rgb_array",
            task=task.model_copy(update={"template": "custom", "scene": scene}),
            scene=scene,
        )

    if task.env_id:
        env_id = task.env_id
    else:
        info = get_template(task.template)
        if _should_use_custom_layout_for_dimensions(
            info.env_ids,
            width=task.width,
            height=task.height,
        ):
            task = task.model_copy(update={"use_custom_layout": True})
            scene = build_custom_scene(task)
            task = _with_custom_goal_metadata(task)
            return ResolvedEnvSpec(
                backend="minigrid",
                env_id="MiniGrid-Custom-v0",
                kwargs={},
                template="custom",
                mission=task.mission,
                seed=task.seed,
                render_mode="rgb_array",
                task=task.model_copy(update={"template": "custom", "scene": scene}),
                scene=scene,
            )
        env_id = choose_env_id(info.env_ids, difficulty=task.difficulty, size=task.size)

    return ResolvedEnvSpec(
        backend="minigrid",
        env_id=env_id,
        kwargs={},
        template=task.template,
        mission=task.mission,
        seed=task.seed,
        render_mode="rgb_array",
        task=task,
        scene=task.scene,
    )


def choose_env_id(
    env_ids: tuple[str, ...],
    *,
    difficulty: int,
    size: int | None = None,
) -> str:
    """Pick an environment ID from a template catalog."""

    if not env_ids:
        raise ValueError("no env IDs available")

    if size is not None:
        size_tokens = (f"{size}x{size}", f"S{size}")
        for env_id in env_ids:
            if any(token in env_id for token in size_tokens):
                return env_id

    index = min(max(difficulty, 1) - 1, len(env_ids) - 1)
    return env_ids[index]


def build_custom_scene(task: TaskSpec) -> CustomSceneSpec:
    """Synthesize a custom MiniGrid scene for prompts outside stock templates."""

    lowered = task.prompt.lower()
    size = task.size or task.width or task.height or 11
    width = task.width or size
    height = task.height or size
    features = _task_features(task)

    if len(features) > 1:
        feature_set = set(features)
        if feature_set == {"door_key", "lava_crossing"}:
            return _build_door_key_lava_crossing_scene(width=width, height=height, task=task)
        raise ValueError(
            "unsupported composed custom environment: "
            + " + ".join(features)
            + ". Supported combinations: door_key + lava_crossing."
        )

    if task.template == "door_key" or (
        "door" in lowered
        and "key" in lowered
        and (
            "lock" in lowered
            or "locked" in lowered
            or "maze" in lowered
            or "room" in lowered
            or "goal" in lowered
        )
    ):
        return _build_locked_door_scene(width=width, height=height, task=task)

    if any(
        phrase in lowered
        for phrase in (
            "obstructed maze",
            "blocked maze",
            "maze",
            "maze with obstacles",
            "obstacle maze",
            "obstructed path",
            "blocked path",
        )
    ):
        return _build_obstructed_maze_scene(width=width, height=height)

    return _build_goal_room_scene(width=width, height=height, task=task)


def _build_obstructed_maze_scene(*, width: int, height: int) -> CustomSceneSpec:
    width = max(width, 9)
    height = max(height, 9)
    objects: list[SceneObjectSpec] = []

    gap_rows = {2: height - 3, 4: 2, 6: height - 3, 8: 2}
    for x, gap_y in gap_rows.items():
        if x >= width - 1:
            break
        for y in range(1, height - 1):
            if y == gap_y:
                continue
            objects.append(SceneObjectSpec(type="wall", x=x, y=y))

    goal_x = width - 2
    goal_y = height - 2
    objects.append(SceneObjectSpec(type="goal", x=goal_x, y=goal_y))
    return CustomSceneSpec(
        width=width,
        height=height,
        agent_pos=(1, 1),
        agent_dir=0,
        max_steps=max(width * height * 4, 100),
        objects=objects,
    )


def _build_locked_door_scene(
    *,
    width: int,
    height: int,
    task: TaskSpec,
) -> CustomSceneSpec:
    width = max(width, 9)
    height = max(height, 9)
    color = task.colors[0] if task.colors else "yellow"
    wall_x = width // 2
    door_y = height // 2
    objects: list[SceneObjectSpec] = []
    for y in range(1, height - 1):
        if y == door_y:
            continue
        objects.append(SceneObjectSpec(type="wall", x=wall_x, y=y))

    objects.extend(
        [
            SceneObjectSpec(type="key", x=2, y=2, color=color),
            SceneObjectSpec(type="door", x=wall_x, y=door_y, color=color, is_locked=True),
            SceneObjectSpec(type="goal", x=width - 2, y=height - 2),
        ]
    )
    return CustomSceneSpec(
        width=width,
        height=height,
        agent_pos=(1, 1),
        agent_dir=0,
        max_steps=max(width * height * 4, 100),
        objects=objects,
    )


def _build_door_key_lava_crossing_scene(
    *,
    width: int,
    height: int,
    task: TaskSpec,
) -> CustomSceneSpec:
    width = max(width, 9)
    height = max(height, 9)
    color = task.colors[0] if task.colors else "yellow"
    door_x = max(4, width // 2)
    door_y = 2
    lava_y = max(5, height // 2 + 1)
    lava_gap_x = min(max(door_x + 2, 6), width - 3)

    objects: list[SceneObjectSpec] = []
    for y in range(1, height - 1):
        if y == door_y:
            continue
        objects.append(SceneObjectSpec(type="wall", x=door_x, y=y))

    for x in range(door_x + 1, width - 1):
        if x == lava_gap_x:
            continue
        objects.append(SceneObjectSpec(type="lava", x=x, y=lava_y))

    objects.extend(
        [
            SceneObjectSpec(type="key", x=2, y=2, color=color),
            SceneObjectSpec(type="door", x=door_x, y=door_y, color=color, is_locked=True),
            SceneObjectSpec(type="goal", x=width - 2, y=height - 2),
        ]
    )
    return CustomSceneSpec(
        width=width,
        height=height,
        agent_pos=(1, 1),
        agent_dir=0,
        max_steps=max(width * height * 5, 120),
        objects=objects,
    )


def _build_goal_room_scene(*, width: int, height: int, task: TaskSpec) -> CustomSceneSpec:
    objects: list[SceneObjectSpec] = [
        SceneObjectSpec(type="goal", x=max(width - 2, 1), y=max(height - 2, 1))
    ]

    colors = list(task.colors)
    object_types = list(task.object_types)
    cursor_x = 2
    cursor_y = 2
    for object_type in object_types:
        if object_type in {"goal", "lava", "water", "bridge", "moving_obstacle", "distractor"}:
            continue
        color = colors[0] if colors else None
        scene_type: Literal["key", "ball", "box"]
        if object_type == "key":
            scene_type = "key"
        elif object_type == "box":
            scene_type = "box"
        else:
            scene_type = "ball"
        objects.append(SceneObjectSpec(type=scene_type, x=cursor_x, y=cursor_y, color=color))
        cursor_x += 2
        if cursor_x >= width - 1:
            cursor_x = 2
            cursor_y += 2

    return CustomSceneSpec(
        width=max(width, 7),
        height=max(height, 7),
        agent_pos=(1, 1),
        agent_dir=0,
        max_steps=max(width * height * 4, 64),
        objects=objects,
    )


def _with_custom_goal_metadata(task: TaskSpec) -> TaskSpec:
    lowered = task.prompt.lower()
    features = _task_features(task)
    if set(features) == {"door_key", "lava_crossing"}:
        goal = GoalSpec(
            kind="sequence",
            text="Pick up the key, unlock the matching door, cross the lava safely, and reach the goal.",
            steps=[
                GoalSpec(kind="pickup", target="key", object_type="key"),
                GoalSpec(kind="unlock", target="door", object_type="door"),
                GoalSpec(
                    kind="avoid",
                    target="lava crossing",
                    object_type="lava",
                    text="Cross the lava safely.",
                ),
                GoalSpec(kind="reach_goal", target="goal", object_type="goal"),
            ],
        )
        return task.model_copy(update={"goal": goal})
    if task.template == "door_key" or (
        "door" in lowered
        and "key" in lowered
        and (
            "lock" in lowered
            or "locked" in lowered
            or "maze" in lowered
            or "room" in lowered
            or "goal" in lowered
        )
    ):
        goal = GoalSpec(
            kind="sequence",
            text="Pick up the key, unlock the matching door, and reach the goal.",
            steps=[
                GoalSpec(kind="pickup", target="key", object_type="key"),
                GoalSpec(kind="unlock", target="door", object_type="door"),
                GoalSpec(kind="reach_goal", target="goal", object_type="goal"),
            ],
        )
        return task.model_copy(update={"goal": goal})
    if "pick up" in lowered or "pickup" in lowered or "fetch" in lowered:
        return task.model_copy(
            update={
                "goal": GoalSpec(
                    kind="pickup",
                    target="target object",
                    text="Pick up the target object.",
                )
            }
        )
    return task.model_copy(
        update={"goal": GoalSpec(kind="reach_goal", target="goal", text="Reach the goal.")}
    )


_DIMENSION_PATTERNS = (
    re.compile(r"\b(?P<width>\d+)\s*(?:x|×|by)\s*(?P<height>\d+)\b", re.IGNORECASE),
    re.compile(
        r"\bwidth\s*[:=]?\s*(?P<width>\d+)\b.{0,24}?\bheight\s*[:=]?\s*(?P<height>\d+)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bheight\s*[:=]?\s*(?P<height>\d+)\b.{0,24}?\bwidth\s*[:=]?\s*(?P<width>\d+)\b",
        re.IGNORECASE,
    ),
)


def extract_requested_dimensions(text: str) -> tuple[int | None, int | None]:
    """Return explicit dimensions mentioned in free-form text."""

    for pattern in _DIMENSION_PATTERNS:
        match = pattern.search(text)
        if match is None:
            continue
        width = int(match.group("width"))
        height = int(match.group("height"))
        return width, height
    return None, None


def _should_use_custom_layout_for_dimensions(
    env_ids: tuple[str, ...],
    *,
    width: int | None,
    height: int | None,
) -> bool:
    if width is None and height is None:
        return False
    if width is None or height is None:
        return True
    if width != height:
        return True

    size = width
    size_tokens = (f"{size}x{size}", f"S{size}")
    return not any(any(token in env_id for token in size_tokens) for env_id in env_ids)


def _task_features(task: TaskSpec) -> list[str]:
    return [feature for feature in task.features if feature]


def _single_feature_template(task: TaskSpec) -> str | None:
    features = _task_features(task)
    if len(features) != 1:
        return None
    return {
        "door_key": "door_key",
        "lava_crossing": "crossing",
        "lava_gap": "lava_gap",
        "fetch": "fetch",
        "memory": "memory",
        "obstacles": "dynamic_obstacles",
    }.get(features[0])

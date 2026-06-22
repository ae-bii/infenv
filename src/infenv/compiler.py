"""Compile TaskSpec objects into concrete MiniGrid environment specs."""

from __future__ import annotations

import re
from typing import Literal, Protocol, cast

from infenv.catalog import get_template
from infenv.catalog import normalize_template_name
from infenv.llm import _infer_scene_features
from infenv.specs import CustomSceneSpec
from infenv.specs import GoalSpec
from infenv.specs import ResolvedEnvSpec
from infenv.specs import SceneObjectSpec
from infenv.specs import TaskSpec

SceneObjectType = Literal["wall", "goal", "lava", "key", "door", "ball", "box"]


class CustomSceneBuilder(Protocol):
    def __call__(self, *, width: int, height: int, task: TaskSpec) -> CustomSceneSpec: ...


CUSTOM_SINGLE_SCENE_BUILDERS: dict[str, CustomSceneBuilder] = {}
CUSTOM_COMPOSED_SCENE_BUILDERS: dict[frozenset[str], CustomSceneBuilder] = {}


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

    inferred_features = _scene_features(task)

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
        task = task.model_copy(update={"features": inferred_features})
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
            task = task.model_copy(update={"features": inferred_features})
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

    features = _scene_features(task)
    width, height = _custom_scene_dimensions(task)

    if len(features) > 1:
        scene = _build_composed_custom_scene(features, width=width, height=height, task=task)
        _validate_custom_scene(task, scene, features)
        return scene

    if features:
        scene = _build_single_custom_scene(features[0], width=width, height=height, task=task)
        _validate_custom_scene(task, scene, features)
        return scene

    lowered = task.prompt.lower()
    if _looks_like_door_key_request(lowered):
        scene = _build_locked_door_scene(width=width, height=height, task=task)
    elif _looks_like_lava_crossing_request(lowered, task.template):
        scene = _build_lava_crossing_scene(width=width, height=height, task=task)
    elif _looks_like_maze_request(lowered):
        scene = _build_obstructed_maze_scene(width=width, height=height)
    elif _looks_like_fetch_request(lowered):
        scene = _build_fetch_scene(width=width, height=height, task=task)
    elif _looks_like_obstacle_request(lowered):
        scene = _build_obstacle_scene(width=width, height=height, task=task)
    elif _contains_unsupported_mechanic(lowered):
        raise ValueError(
            "unsupported custom environment request: "
            f"{task.prompt}. Supported mechanics include door-key, lava crossing, maze, fetch, obstacles, and plain rooms."
        )
    else:
        scene = _build_goal_room_scene(width=width, height=height, task=task)

    inferred = _scene_features(task)
    _validate_custom_scene(task, scene, inferred or _scene_features_from_prompt(task.prompt))
    return scene


def _scene_features(task: TaskSpec) -> list[str]:
    features = list(_task_features(task))
    template_feature = _template_feature(task.template)
    if template_feature and template_feature not in features:
        features.append(template_feature)
    for feature in _infer_scene_features(task.prompt):
        if feature not in features:
            features.append(feature)
    return features


def _scene_features_from_prompt(prompt: str) -> list[str]:
    return _infer_scene_features(prompt)


def _build_single_custom_scene(
    feature: str, *, width: int, height: int, task: TaskSpec
) -> CustomSceneSpec:
    builder = CUSTOM_SINGLE_SCENE_BUILDERS.get(feature)
    if builder is None:
        raise ValueError(
            "unsupported custom environment feature: "
            f"{feature}. Supported features: door_key, lava_crossing, maze, fetch, obstacles."
        )
    return builder(width=width, height=height, task=task)


def _build_composed_custom_scene(
    features: list[str],
    *,
    width: int,
    height: int,
    task: TaskSpec,
) -> CustomSceneSpec:
    feature_set = frozenset(features)
    builder = CUSTOM_COMPOSED_SCENE_BUILDERS.get(feature_set)
    if builder is not None:
        return builder(width=width, height=height, task=task)

    if "obstacles" in feature_set:
        base_features = [feature for feature in features if feature != "obstacles"]
        if len(base_features) == 1:
            base_scene = _build_single_custom_scene(
                base_features[0], width=width, height=height, task=task
            )
            return _decorate_scene_with_obstacles(base_scene, task)
        base_builder = CUSTOM_COMPOSED_SCENE_BUILDERS.get(frozenset(base_features))
        if base_builder is not None:
            base_scene = base_builder(width=width, height=height, task=task)
            return _decorate_scene_with_obstacles(base_scene, task)

    raise ValueError(
        "unsupported composed custom environment: "
        + " + ".join(features)
        + ". Supported combinations: "
        + ", ".join(
            [
                "door_key + lava_crossing",
                "door_key + maze",
                "lava_crossing + maze",
                "fetch + obstacles",
                "maze + obstacles",
            ]
        )
        + "."
    )


def _decorate_scene_with_obstacles(scene: CustomSceneSpec, task: TaskSpec) -> CustomSceneSpec:
    occupied = {(item.x, item.y) for item in scene.objects}
    candidates = [
        (scene.width - 3, 2),
        (2, scene.height - 3),
        (scene.width - 4, scene.height - 4),
        (scene.width - 3, scene.height // 2),
    ]
    added = 0
    for index, (x, y) in enumerate(candidates):
        if x <= 0 or y <= 0 or x >= scene.width - 1 or y >= scene.height - 1:
            continue
        if (x, y) in occupied:
            continue
        scene.objects.append(
            SceneObjectSpec(
                type="ball" if index % 2 == 0 else "box",
                x=x,
                y=y,
                color=task.colors[index % len(task.colors)] if task.colors else None,
            )
        )
        added += 1
    if added == 0:
        fallback = _first_free_scene_cell(
            scene.width,
            scene.height,
            occupied,
            preferred_positions=[(scene.width // 2, scene.height // 2)],
        )
        if fallback is not None:
            fallback_x, fallback_y = fallback
            scene.objects.append(
                SceneObjectSpec(
                    type="box",
                    x=fallback_x,
                    y=fallback_y,
                    color=task.colors[0] if task.colors else None,
                )
            )
    return scene


def _first_free_scene_cell(
    width: int,
    height: int,
    occupied: set[tuple[int, int]],
    *,
    preferred_positions: list[tuple[int, int]] | None = None,
) -> tuple[int, int] | None:
    seen: set[tuple[int, int]] = set()
    for x, y in preferred_positions or []:
        if (x, y) in seen:
            continue
        seen.add((x, y))
        if x <= 0 or y <= 0 or x >= width - 1 or y >= height - 1:
            continue
        if (x, y) not in occupied:
            return x, y
    for y in range(1, height - 1):
        for x in range(1, width - 1):
            if (x, y) in occupied or (x, y) in seen:
                continue
            return x, y
    return None


def _looks_like_door_key_request(text: str) -> bool:
    return (
        "door key" in text
        or "locked door" in text
        or (
            "door" in text
            and "key" in text
            and any(
                marker in text
                for marker in (
                    "room",
                    "goal",
                    "maze",
                    "lock",
                    "locked",
                    "unlock",
                    "gate",
                )
            )
        )
    )


def _looks_like_lava_crossing_request(text: str, template: str) -> bool:
    return (
        template in {"crossing", "lava_gap"}
        or "lava crossing" in text
        or ("lava" in text and "crossing" in text)
    )


def _looks_like_maze_request(text: str) -> bool:
    return any(
        phrase in text
        for phrase in (
            "obstructed maze",
            "blocked maze",
            "maze with obstacles",
            "obstacle maze",
            "obstructed path",
            "blocked path",
            "maze",
        )
    )


def _looks_like_fetch_request(text: str) -> bool:
    return any(
        phrase in text
        for phrase in (
            "fetch",
            "pick up",
            "pickup",
            "target object",
            "requested object",
            "requested item",
            "choose the correct one",
            "choose the correct object",
            "select the correct object",
            "multiple objects",
        )
    )


def _looks_like_obstacle_request(text: str) -> bool:
    return any(
        phrase in text
        for phrase in (
            "dynamic obstacle",
            "moving obstacle",
            "moving obstacles",
            "obstacles",
            "hazards",
            "distractors",
        )
    )


def _contains_unsupported_mechanic(text: str) -> bool:
    return any(
        phrase in text
        for phrase in (
            "bridge",
            "water",
            "river",
            "chasm",
            "pit",
            "hole",
            "teleport",
            "portal",
            "rope",
            "ladder",
            "conveyor",
            "gravity",
            "physics",
        )
    )


def _custom_scene_dimensions(task: TaskSpec) -> tuple[int, int]:
    size = task.size or task.width or task.height or 11
    width = task.width or size
    height = task.height or size
    if width < 7 or height < 7:
        raise ValueError(
            f"custom scene dimensions {width}x{height} are too small for a playable MiniGrid scene"
        )
    return width, height


def _build_obstructed_maze_scene(
    *, width: int, height: int, task: TaskSpec | None = None
) -> CustomSceneSpec:
    del task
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


def _build_lava_crossing_scene(*, width: int, height: int, task: TaskSpec) -> CustomSceneSpec:
    del task
    width = max(width, 7)
    height = max(height, 7)
    lava_y = min(max(3, height // 2), height - 3)
    gap_x = min(max(2, width // 2), width - 3)

    objects = [
        SceneObjectSpec(type="lava", x=x, y=lava_y) for x in range(1, width - 1) if x != gap_x
    ]
    objects.append(SceneObjectSpec(type="goal", x=width - 2, y=height - 2))
    return CustomSceneSpec(
        width=width,
        height=height,
        agent_pos=(1, 1),
        agent_dir=0,
        max_steps=max(width * height * 4, 100),
        objects=objects,
    )


def _build_door_key_maze_scene(*, width: int, height: int, task: TaskSpec) -> CustomSceneSpec:
    width = max(width, 7)
    height = max(height, 7)
    color = task.colors[0] if task.colors else "yellow"
    door_x = max(4, width // 3)
    door_y = min(max(2, height // 2), height - 3)
    objects: list[SceneObjectSpec] = []

    for y in range(1, height - 1):
        if y == door_y:
            continue
        objects.append(SceneObjectSpec(type="wall", x=door_x, y=y))

    for index, x in enumerate(range(door_x + 2, width - 2, 2)):
        gap_y = 2 if index % 2 == 0 else height - 3
        for y in range(1, height - 1):
            if y == gap_y:
                continue
            objects.append(SceneObjectSpec(type="wall", x=x, y=y))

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


def _build_lava_crossing_maze_scene(*, width: int, height: int, task: TaskSpec) -> CustomSceneSpec:
    width = max(width, 7)
    height = max(height, 7)
    lava_y = min(max(4, height // 2), height - 3)
    gap_x = min(max(2, width // 2), width - 3)
    objects: list[SceneObjectSpec] = []

    for index, x in enumerate(range(2, gap_x, 2)):
        gap_y = 2 if index % 2 == 0 else lava_y - 1
        for y in range(1, lava_y):
            if y == gap_y:
                continue
            objects.append(SceneObjectSpec(type="wall", x=x, y=y))

    for x in range(1, width - 1):
        if x == gap_x:
            continue
        objects.append(SceneObjectSpec(type="lava", x=x, y=lava_y))

    objects.append(SceneObjectSpec(type="goal", x=width - 2, y=height - 2))
    return CustomSceneSpec(
        width=width,
        height=height,
        agent_pos=(1, 1),
        agent_dir=0,
        max_steps=max(width * height * 5, 120),
        objects=objects,
    )


def _build_fetch_scene(*, width: int, height: int, task: TaskSpec) -> CustomSceneSpec:
    width = max(width, 7)
    height = max(height, 7)
    target_type = _fetch_target_object_type(task)
    target_color = task.colors[0] if task.colors else "yellow"
    object_types = [item for item in task.object_types if item not in {"goal", "lava", "water"}]
    distractor_count = max(task.num_distractors, max(task.num_objects or 0, 3) - 1)

    objects: list[SceneObjectSpec] = [
        SceneObjectSpec(type=target_type, x=width - 2, y=height - 2, color=target_color)
    ]

    distractor_types = [obj for obj in object_types if obj != target_type]
    if not distractor_types:
        distractor_types = ["ball", "box", "key"]
    distractor_positions = [
        (2, 2),
        (width - 3, 2),
        (2, height - 3),
        (width // 2, height // 2),
    ]
    occupied = {(item.x, item.y) for item in objects}
    for index in range(distractor_count):
        position = _first_free_scene_cell(
            width,
            height,
            occupied,
            preferred_positions=distractor_positions[index:] + distractor_positions[:index],
        )
        if position is None:
            break
        x, y = position
        scene_type = distractor_types[index % len(distractor_types)]
        if scene_type not in {"key", "ball", "box"}:
            scene_type = "ball"
        occupied.add((x, y))
        objects.append(
            SceneObjectSpec(
                type=cast(SceneObjectType, scene_type),
                x=x,
                y=y,
                color=task.colors[(index + 1) % len(task.colors)] if task.colors else None,
            )
        )

    return CustomSceneSpec(
        width=width,
        height=height,
        agent_pos=(1, 1),
        agent_dir=0,
        max_steps=max(width * height * 4, 100),
        objects=objects,
    )


def _build_fetch_obstacles_scene(*, width: int, height: int, task: TaskSpec) -> CustomSceneSpec:
    width = max(width, 7)
    height = max(height, 7)
    target_type = _fetch_target_object_type(task)
    target_color = task.colors[0] if task.colors else "yellow"
    objects: list[SceneObjectSpec] = [
        SceneObjectSpec(type=target_type, x=width - 2, y=height - 2, color=target_color)
    ]

    for x in range(2, width - 2, 3):
        gap_y = 2 if (x // 3) % 2 == 0 else height - 3
        for y in range(1, height - 1):
            if y == gap_y:
                continue
            objects.append(SceneObjectSpec(type="wall", x=x, y=y))

    occupied = {(item.x, item.y) for item in objects}
    for index, position in enumerate(
        [
            (2, 2),
            (width - 3, 2),
            (2, height - 3),
            (width // 2, height // 2),
        ]
    ):
        x, y = (
            _first_free_scene_cell(width, height, occupied, preferred_positions=[position])
            or position
        )
        if (x, y) in occupied:
            continue
        occupied.add((x, y))
        objects.append(
            SceneObjectSpec(
                type="ball" if index % 2 == 0 else "box",
                x=x,
                y=y,
                color=task.colors[index % len(task.colors)] if task.colors else None,
            )
        )

    return CustomSceneSpec(
        width=width,
        height=height,
        agent_pos=(1, 1),
        agent_dir=0,
        max_steps=max(width * height * 5, 120),
        objects=objects,
    )


def _build_obstacle_scene(*, width: int, height: int, task: TaskSpec) -> CustomSceneSpec:
    width = max(width, 7)
    height = max(height, 7)
    objects: list[SceneObjectSpec] = []
    for index, x in enumerate(range(2, width - 2, 3)):
        gap_y = 2 if index % 2 == 0 else height - 3
        for y in range(1, height - 1):
            if y == gap_y:
                continue
            objects.append(SceneObjectSpec(type="wall", x=x, y=y))
    objects.extend(
        [
            SceneObjectSpec(
                type="ball",
                x=width - 2,
                y=height - 2,
                color=task.colors[0] if task.colors else None,
            ),
            SceneObjectSpec(type="goal", x=width - 2, y=height - 3),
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


def _with_custom_goal_metadata(task: TaskSpec) -> TaskSpec:
    lowered = task.prompt.lower()
    feature_set = set(_scene_features(task))

    if {"door_key", "lava_crossing"} <= feature_set:
        return task.model_copy(
            update={
                "goal": _sequence_goal(
                    "Pick up the key, unlock the matching door, cross the lava safely, and reach the goal.",
                    [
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
            }
        )
    if {"door_key", "maze"} <= feature_set:
        return task.model_copy(
            update={
                "goal": _sequence_goal(
                    "Pick up the key, unlock the matching door, navigate the maze, and reach the goal.",
                    [
                        GoalSpec(kind="pickup", target="key", object_type="key"),
                        GoalSpec(kind="unlock", target="door", object_type="door"),
                        GoalSpec(
                            kind="avoid",
                            target="maze",
                            object_type="wall",
                            text="Navigate the maze safely.",
                        ),
                        GoalSpec(kind="reach_goal", target="goal", object_type="goal"),
                    ],
                )
            }
        )
    if {"lava_crossing", "maze"} <= feature_set:
        return task.model_copy(
            update={
                "goal": _sequence_goal(
                    "Navigate the maze, cross the lava safely, and reach the goal.",
                    [
                        GoalSpec(
                            kind="avoid",
                            target="maze",
                            object_type="wall",
                            text="Navigate the maze safely.",
                        ),
                        GoalSpec(
                            kind="avoid",
                            target="lava crossing",
                            object_type="lava",
                            text="Cross the lava safely.",
                        ),
                        GoalSpec(kind="reach_goal", target="goal", object_type="goal"),
                    ],
                )
            }
        )
    if {"fetch", "obstacles"} <= feature_set:
        return task.model_copy(
            update={
                "goal": _sequence_goal(
                    "Navigate around the obstacles and pick up the target object.",
                    [
                        GoalSpec(
                            kind="avoid",
                            target="obstacles",
                            object_type="wall",
                            text="Navigate around the obstacles.",
                        ),
                        GoalSpec(
                            kind="pickup",
                            target="target object",
                            object_type=_fetch_target_object_type(task),
                        ),
                    ],
                )
            }
        )
    if "door_key" in feature_set or _looks_like_door_key_request(lowered):
        return task.model_copy(
            update={
                "goal": _sequence_goal(
                    "Pick up the key, unlock the matching door, and reach the goal.",
                    [
                        GoalSpec(kind="pickup", target="key", object_type="key"),
                        GoalSpec(kind="unlock", target="door", object_type="door"),
                        GoalSpec(kind="reach_goal", target="goal", object_type="goal"),
                    ],
                )
            }
        )
    if "lava_crossing" in feature_set or _looks_like_lava_crossing_request(lowered, task.template):
        return task.model_copy(
            update={
                "goal": _sequence_goal(
                    "Cross the lava safely and reach the goal.",
                    [
                        GoalSpec(
                            kind="avoid",
                            target="lava crossing",
                            object_type="lava",
                            text="Cross the lava safely.",
                        ),
                        GoalSpec(kind="reach_goal", target="goal", object_type="goal"),
                    ],
                )
            }
        )
    if "maze" in feature_set or _looks_like_maze_request(lowered):
        return task.model_copy(
            update={
                "goal": _sequence_goal(
                    "Navigate the maze and reach the goal.",
                    [
                        GoalSpec(
                            kind="avoid",
                            target="maze",
                            object_type="wall",
                            text="Navigate the maze safely.",
                        ),
                        GoalSpec(kind="reach_goal", target="goal", object_type="goal"),
                    ],
                )
            }
        )
    if "obstacles" in feature_set or _looks_like_obstacle_request(lowered):
        return task.model_copy(
            update={
                "goal": _sequence_goal(
                    "Navigate around the obstacles and reach the goal.",
                    [
                        GoalSpec(
                            kind="avoid",
                            target="obstacles",
                            object_type="wall",
                            text="Navigate around the obstacles.",
                        ),
                        GoalSpec(kind="reach_goal", target="goal", object_type="goal"),
                    ],
                )
            }
        )
    if "fetch" in feature_set or _looks_like_fetch_request(lowered):
        return task.model_copy(
            update={
                "goal": GoalSpec(
                    kind="pickup",
                    target="target object",
                    object_type=_fetch_target_object_type(task),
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


def _template_feature(template: str) -> str | None:
    return {
        "door_key": "door_key",
        "crossing": "lava_crossing",
        "lava_gap": "lava_crossing",
        "fetch": "fetch",
        "maze": "maze",
        "dynamic_obstacles": "obstacles",
        "obstacles": "obstacles",
        "memory": "memory",
    }.get(template)


CUSTOM_SINGLE_SCENE_BUILDERS.update(
    {
        "door_key": _build_locked_door_scene,
        "lava_crossing": _build_lava_crossing_scene,
        "lava_gap": _build_lava_crossing_scene,
        "crossing": _build_lava_crossing_scene,
        "maze": _build_obstructed_maze_scene,
        "fetch": _build_fetch_scene,
        "obstacles": _build_obstacle_scene,
        "dynamic_obstacles": _build_obstacle_scene,
    }
)

CUSTOM_COMPOSED_SCENE_BUILDERS.update(
    {
        frozenset({"door_key", "lava_crossing"}): _build_door_key_lava_crossing_scene,
        frozenset({"door_key", "maze"}): _build_door_key_maze_scene,
        frozenset({"lava_crossing", "maze"}): _build_lava_crossing_maze_scene,
        frozenset({"fetch", "obstacles"}): _build_fetch_obstacles_scene,
        frozenset({"maze", "obstacles"}): _build_obstacle_scene,
    }
)


def _sequence_goal(text: str, steps: list[GoalSpec]) -> GoalSpec:
    return GoalSpec(kind="sequence", text=text, steps=steps)


def _fetch_target_object_type(task: TaskSpec) -> SceneObjectType:
    for object_type in task.object_types:
        if object_type in {"goal", "lava", "water", "bridge", "moving_obstacle", "distractor"}:
            continue
        if object_type in {"key", "ball", "box"}:
            return cast(SceneObjectType, object_type)
    return "ball"


def _validate_custom_scene(task: TaskSpec, scene: CustomSceneSpec, features: list[str]) -> None:
    if scene.width <= 0 or scene.height <= 0:
        raise ValueError("custom scene must have positive dimensions")
    if scene.width < 7 or scene.height < 7:
        raise ValueError(
            f"custom scene dimensions {scene.width}x{scene.height} are too small for a playable MiniGrid scene"
        )

    objects = scene.objects
    occupied: set[tuple[int, int]] = set()
    for item in objects:
        position = (item.x, item.y)
        if position in occupied:
            raise ValueError(f"custom scene has overlapping objects at {position}")
        occupied.add(position)

    if not any(item.type == "goal" for item in objects) and "fetch" not in set(features):
        raise ValueError("custom scene must include a goal object")

    if any(feature in features for feature in ("door_key",)) and not any(
        item.type == "key" for item in objects
    ):
        raise ValueError("door-key scenes must include a matching key")
    if any(feature in features for feature in ("door_key",)) and not any(
        item.type == "door" and item.is_locked for item in objects
    ):
        raise ValueError("door-key scenes must include a locked door")

    if any(feature in features for feature in ("lava_crossing",)) and not any(
        item.type == "lava" for item in objects
    ):
        raise ValueError("lava-crossing scenes must include lava tiles")

    if any(feature in features for feature in ("maze", "obstacles")) and not any(
        item.type == "wall" for item in objects
    ):
        raise ValueError("maze/obstacle scenes must include wall obstacles")

    if "fetch" in features and not any(item.type in {"key", "ball", "box"} for item in objects):
        raise ValueError("fetch scenes must include a pickable target object")

    if task.width is not None and scene.width != task.width:
        raise ValueError(
            f"custom scene width {scene.width} does not match requested width {task.width}"
        )
    if task.height is not None and scene.height != task.height:
        raise ValueError(
            f"custom scene height {scene.height} does not match requested height {task.height}"
        )

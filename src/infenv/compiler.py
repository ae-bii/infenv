"""Compile TaskSpec objects into concrete MiniGrid environment specs."""

from __future__ import annotations

from infenv.catalog import get_template
from infenv.specs import ResolvedEnvSpec, TaskSpec


def compile_task(task: TaskSpec) -> ResolvedEnvSpec:
    """Turn a semantic task into a concrete MiniGrid env specification."""

    if task.backend != "minigrid":
        raise ValueError(f"unsupported backend: {task.backend}")

    if task.env_id:
        env_id = task.env_id
    else:
        if task.use_custom_layout:
            raise ValueError("custom layouts are not supported by the MiniGrid compiler")
        info = get_template(task.template)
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

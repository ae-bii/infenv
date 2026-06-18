"""Symbolic environment solver."""

from __future__ import annotations

from collections import deque

from pydantic import BaseModel, ConfigDict, Field

from infenv.schema import SceneSpec
from infenv.world import Action, World


class SolveResult(BaseModel):
    """Result of attempting to solve a scene."""

    model_config = ConfigDict(extra="forbid")

    success: bool
    actions: list[str] = Field(default_factory=list)
    events: list[str] = Field(default_factory=list)
    steps: int = 0
    failure_reason: str | None = None


def solve_scene(spec: SceneSpec, max_steps: int = 500) -> SolveResult:
    """Solve a scene with BFS over symbolic world state."""
    initial_world = World(spec)
    if initial_world.success:
        return SolveResult(success=True, actions=[], events=list(initial_world.event_log), steps=0)

    queue: deque[tuple[World, list[Action]]] = deque([(initial_world, [])])
    visited = {initial_world.state_key()}
    while queue:
        world, path = queue.popleft()
        if len(path) >= max_steps:
            continue

        for action in _candidate_actions(world):
            candidate = world.clone()
            before_key = candidate.state_key()
            candidate.step(action)
            after_key = candidate.state_key()
            if after_key == before_key:
                continue
            if after_key in visited:
                continue

            next_path = [*path, action]
            if candidate.success:
                return SolveResult(
                    success=True,
                    actions=[step.value for step in next_path],
                    events=list(candidate.event_log),
                    steps=len(next_path),
                )

            visited.add(after_key)
            queue.append((candidate, next_path))

    return SolveResult(
        success=False,
        steps=max_steps,
        failure_reason="No plan found within max_steps",
    )


def _candidate_actions(world: World) -> list[Action]:
    actions = [Action.UP, Action.DOWN, Action.LEFT, Action.RIGHT]

    if world._pickup_candidates():
        actions.append(Action.PICKUP)
    if world._adjacent_doors():
        actions.append(Action.TOGGLE)
    if world.inventory and world.spec.goal.type == "place_object":
        actions.append(Action.DROP)

    return actions

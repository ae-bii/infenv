"""Symbolic environment solver."""

from __future__ import annotations

from collections import deque

from pydantic import BaseModel, ConfigDict, Field

from infenv.schema import GoalExpr
from infenv.schema import SceneSpec
from infenv.verifier import verify
from infenv.world import Action, World


class SolveResult(BaseModel):
    """Result of attempting to solve a scene."""

    model_config = ConfigDict(extra="forbid")

    success: bool
    actions: list[str] = Field(default_factory=list)
    events: list[str] = Field(default_factory=list)
    steps: int = 0
    failure_reason: str | None = None
    goal: dict[str, object] = Field(default_factory=dict)


def solve_scene(spec: SceneSpec, max_steps: int = 500) -> SolveResult:
    """Solve a scene with BFS over symbolic world state."""
    initial_world = World(spec)
    if initial_world.success:
        verification = verify(initial_world, spec.active_goal)
        return SolveResult(
            success=verification.success,
            actions=[],
            events=verification.events,
            steps=0,
            failure_reason=verification.failure_reason,
            goal=verification.goal,
        )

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
                verification = verify(candidate, spec.active_goal)
                return SolveResult(
                    success=verification.success,
                    actions=[step.value for step in next_path],
                    events=verification.events,
                    steps=len(next_path),
                    failure_reason=verification.failure_reason,
                    goal=verification.goal,
                )

            visited.add(after_key)
            queue.append((candidate, next_path))

    verification = verify(initial_world, spec.active_goal)
    return SolveResult(
        success=False,
        steps=max_steps,
        failure_reason="No plan found within max_steps",
        goal=verification.goal,
    )


def _candidate_actions(world: World) -> list[Action]:
    actions = [Action.UP, Action.DOWN, Action.LEFT, Action.RIGHT]
    active_goal = world.spec.active_goal

    if world._pickup_candidates():
        actions.append(Action.PICKUP)
    if world._adjacent_doors():
        actions.append(Action.TOGGLE)
    if world.inventory and (
        isinstance(active_goal, GoalExpr) or getattr(active_goal, "type", None) == "place_object"
    ):
        actions.append(Action.DROP)

    return actions

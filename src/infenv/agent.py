"""Symbolic environment solver."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable

from pydantic import BaseModel, ConfigDict, Field

from infenv.schema import GoalExpr
from infenv.schema import goal_is_satisfied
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


class GoalPlanner:
    """Recursive planner for compositional goal expressions."""

    def __init__(self, max_steps: int = 500):
        self.max_steps = max_steps

    def solve_goal_expr(self, world: World, goal_expr: GoalExpr) -> list[Action]:
        """Return a plan that satisfies the requested goal expression."""
        plan = self.plan_goal_expr(world.clone(), goal_expr, remaining_steps=self.max_steps)
        if plan is None:
            raise ValueError("No plan found within max_steps")
        return plan

    def plan_goal_expr(
        self,
        world: World,
        goal_expr: GoalExpr,
        remaining_steps: int | None = None,
    ) -> list[Action] | None:
        """Return a plan for a goal expression without mutating the input world."""
        remaining = self.max_steps if remaining_steps is None else max(0, remaining_steps)
        if remaining <= 0:
            return None

        if goal_expr.kind == "predicate":
            return self._plan_predicate(world, goal_expr, remaining)

        if goal_expr.kind == "not":
            child = goal_expr.children[0]
            return [] if not goal_is_satisfied(world, child) else None

        if goal_expr.kind == "or":
            return self._plan_or(world, goal_expr.children, remaining)

        if goal_expr.kind in {"and", "sequence"}:
            children = list(goal_expr.children)
            if goal_expr.kind == "and":
                children = _order_conjunctive_children(children)
            return self._plan_children(world, children, remaining)

        return None

    def _plan_predicate(
        self,
        world: World,
        goal_expr: GoalExpr,
        remaining_steps: int,
    ) -> list[Action] | None:
        if goal_is_satisfied(world, goal_expr):
            return []

        plan = _search_actions(
            world,
            lambda candidate: goal_is_satisfied(candidate, goal_expr),
            max_steps=remaining_steps,
        )
        return plan

    def _plan_children(
        self,
        world: World,
        children: list[GoalExpr],
        remaining_steps: int,
    ) -> list[Action] | None:
        plan: list[Action] = []
        current_world = world.clone()

        for child in children:
            child_plan = self.plan_goal_expr(
                current_world,
                child,
                remaining_steps=remaining_steps - len(plan),
            )
            if child_plan is None:
                return None
            if len(plan) + len(child_plan) > remaining_steps:
                return None
            if not _apply_actions(current_world, child_plan):
                return None
            plan.extend(child_plan)

        return plan

    def _plan_or(
        self,
        world: World,
        children: list[GoalExpr],
        remaining_steps: int,
    ) -> list[Action] | None:
        best_plan: list[Action] | None = None
        best_length: int | None = None

        for child in children:
            child_world = world.clone()
            child_plan = self.plan_goal_expr(child_world, child, remaining_steps=remaining_steps)
            if child_plan is None:
                continue
            if len(child_plan) > remaining_steps:
                continue
            if best_plan is None or best_length is None or len(child_plan) < best_length:
                best_plan = child_plan
                best_length = len(child_plan)

        return best_plan


def solve_scene(spec: SceneSpec, max_steps: int = 500) -> SolveResult:
    """Solve a scene with the symbolic planner and BFS fallback."""
    initial_world = World(spec)
    active_goal = spec.active_goal
    if active_goal is None:
        verification = verify(initial_world, active_goal)
        return SolveResult(
            success=False,
            steps=0,
            failure_reason="scene does not define an active goal",
            goal=verification.goal,
        )

    if initial_world.success:
        verification = verify(initial_world, active_goal)
        return SolveResult(
            success=verification.success,
            actions=[],
            events=verification.events,
            steps=0,
            failure_reason=verification.failure_reason,
            goal=verification.goal,
        )

    plan: list[Action] | None = None
    planner = GoalPlanner(max_steps=max_steps)
    if isinstance(active_goal, GoalExpr):
        plan = planner.plan_goal_expr(initial_world.clone(), active_goal, remaining_steps=max_steps)

    if plan is None:
        plan = _search_actions(
            initial_world.clone(),
            lambda candidate: goal_is_satisfied(candidate, active_goal),
            max_steps=max_steps,
        )

    if plan is None:
        verification = verify(initial_world, active_goal)
        return SolveResult(
            success=False,
            steps=max_steps,
            failure_reason="No plan found within max_steps",
            goal=verification.goal,
        )

    final_world = initial_world.clone()
    if not _apply_actions(final_world, plan):
        if isinstance(active_goal, GoalExpr):
            fallback_plan = _search_actions(
                initial_world.clone(),
                lambda candidate: goal_is_satisfied(candidate, active_goal),
                max_steps=max_steps,
            )
            if fallback_plan is not None:
                fallback_world = initial_world.clone()
                if _apply_actions(fallback_world, fallback_plan):
                    verification = verify(fallback_world, active_goal)
                    return SolveResult(
                        success=verification.success,
                        actions=[step.value for step in fallback_plan],
                        events=verification.events,
                        steps=len(fallback_plan),
                        failure_reason=verification.failure_reason,
                        goal=verification.goal,
                    )

        verification = verify(final_world, active_goal)
        return SolveResult(
            success=False,
            actions=[step.value for step in plan],
            events=verification.events,
            steps=len(plan),
            failure_reason=verification.failure_reason or "plan execution failed",
            goal=verification.goal,
        )

    verification = verify(final_world, active_goal)
    return SolveResult(
        success=verification.success,
        actions=[step.value for step in plan],
        events=verification.events,
        steps=len(plan),
        failure_reason=verification.failure_reason,
        goal=verification.goal,
    )


def solve_goal_expr(world: World, goal_expr: GoalExpr, max_steps: int = 500) -> list[Action]:
    """Return a concrete action list that satisfies a compositional goal expression."""
    planner = GoalPlanner(max_steps=max_steps)
    return planner.solve_goal_expr(world, goal_expr)


def _search_actions(
    initial_world: World,
    is_goal: Callable[[World], bool],
    *,
    max_steps: int,
) -> list[Action] | None:
    if is_goal(initial_world):
        return []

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
            if candidate.failed:
                continue
            next_path = [*path, action]
            if is_goal(candidate):
                return next_path
            if after_key == before_key or after_key in visited:
                continue

            visited.add(after_key)
            queue.append((candidate, next_path))

    return None


def _candidate_actions(world: World) -> list[Action]:
    actions = [Action.UP, Action.DOWN, Action.LEFT, Action.RIGHT]
    active_goal = world.spec.active_goal

    if world._pickup_candidates():
        actions.append(Action.PICKUP)
    if world._adjacent_doors() or world._adjacent_boxes():
        actions.append(Action.TOGGLE)
    if world.inventory and (
        isinstance(active_goal, GoalExpr) or getattr(active_goal, "type", None) == "place_object"
    ):
        actions.append(Action.DROP)
    if any(obj.type == "moving_obstacle" for obj in world.objects.values()):
        actions.append(Action.WAIT)

    return actions


def _apply_actions(world: World, actions: list[Action]) -> bool:
    for action in actions:
        world.step(action)
        if world.failed:
            return False
    return True


def _goal_priority(goal_expr: GoalExpr) -> int:
    if goal_expr.kind != "predicate":
        return 10

    predicate = (goal_expr.predicate or "").strip().lower()
    if predicate in {"has", "picked_up"}:
        return 0
    if predicate in {"open", "unlocked"}:
        return 1
    if predicate in {"reached", "at", "adjacent"}:
        return 2
    if predicate in {"object_near", "object_on"}:
        return 3
    if predicate == "avoid":
        return 4
    return 5


def _order_conjunctive_children(children: list[GoalExpr]) -> list[GoalExpr]:
    return [
        child
        for _, child in sorted(
            enumerate(children),
            key=lambda item: (_goal_priority(item[1]), item[0]),
        )
    ]

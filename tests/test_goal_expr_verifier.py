from __future__ import annotations

from random import Random

from infenv.agent import solve_goal_expr
from infenv.parser import TaskRequest
from infenv.registry import get_template
from infenv.verifier import verify
from infenv.world import World


def test_goal_expr_verifier_reports_success_after_goal_planner_solution() -> None:
    template = get_template("put_near")
    assert template is not None

    scene = template.generate(
        TaskRequest(
            template="put_near",
            width=8,
            height=8,
            difficulty=2,
            seed=2,
            mission="put the red ball next to the blue box",
            colors=["red", "blue"],
            object_types=["ball", "box"],
            num_rooms=None,
            num_objects=None,
            num_distractors=0,
            num_obstacles=0,
            requires_key=False,
            has_locked_door=False,
            has_lava=False,
            has_dynamic_obstacles=False,
            partial_observability=False,
            memory=False,
            goal_expr=None,
        ),
        Random(2),
    )
    assert scene.goal_expr is not None
    goal_expr = scene.goal_expr

    world = World(scene)
    plan = solve_goal_expr(world, goal_expr)
    for action in plan:
        world.step(action)

    verification = verify(world, goal_expr)

    assert verification.success is True
    assert verification.failure_reason is None
    assert "goal_success" in verification.events

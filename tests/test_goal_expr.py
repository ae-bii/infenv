from __future__ import annotations

from typing import Literal

from infenv.agent import solve_scene
from infenv.schema import AgentSpec
from infenv.schema import DoorSpec
from infenv.schema import GoalExpr
from infenv.schema import ObjectSpec
from infenv.schema import RoomSpec
from infenv.schema import SceneSpec
from infenv.validator import validate_scene
from infenv.verifier import verify
from infenv.world import World


def _goal_expr_scene(
    kind: Literal["predicate", "and", "or", "not", "sequence"] = "sequence",
) -> SceneSpec:
    goal_expr = GoalExpr(
        kind=kind,
        children=[
            GoalExpr(kind="predicate", predicate="has", args={"object": "key_blue_1"}),
            GoalExpr(kind="predicate", predicate="unlocked", args={"door": "door_blue_1"}),
        ],
    )
    return SceneSpec(
        name="goal_expr_scene",
        seed=0,
        width=12,
        height=8,
        theme="warehouse",
        rooms=[
            RoomSpec(id="left", rect=(1, 1, 5, 6)),
            RoomSpec(id="right", rect=(6, 1, 5, 6)),
        ],
        doors=[
            DoorSpec(
                id="door_blue_1",
                position=(5, 3),
                color="blue",
                locked=True,
                connects=("left", "right"),
            )
        ],
        objects=[
            ObjectSpec(
                id="key_blue_1",
                type="key",
                position=(2, 3),
                color="blue",
                pickup=True,
            )
        ],
        agent=AgentSpec(position=(2, 2), inventory=[]),
        goal_expr=goal_expr,
        mission="pick up the blue key then unlock the blue door",
    )


def test_goal_expr_scene_validates_and_verifies() -> None:
    scene = _goal_expr_scene(kind="and")
    world = World(scene)

    report = validate_scene(scene)
    verification = verify(world, scene.goal_expr)

    assert report.valid is True
    assert verification.success is False
    assert verification.goal["kind"] == "and"


def test_goal_expr_sequence_solver_finds_plan() -> None:
    scene = _goal_expr_scene(kind="sequence")
    result = solve_scene(scene)

    assert result.success is True
    assert result.goal["kind"] == "sequence"
    assert any(action == "pickup" for action in result.actions)
    assert any(action == "toggle" for action in result.actions)

from __future__ import annotations

from random import Random

from infenv.agent import solve_goal_expr
from infenv.parser import TaskRequest
from infenv.registry import get_template
from infenv.schema import AgentSpec
from infenv.schema import DoorSpec
from infenv.schema import GoalExpr
from infenv.schema import ObjectSpec
from infenv.schema import RoomSpec
from infenv.schema import SceneSpec
from infenv.verifier import verify
from infenv.world import Action
from infenv.world import World


def test_goal_expr_sequence_solver_unlocks_then_picks_up_target() -> None:
    scene = _locked_can_scene(
        goal_expr=GoalExpr(
            kind="sequence",
            children=[
                GoalExpr(kind="predicate", predicate="unlocked", args={"door": "door_blue_1"}),
                GoalExpr(kind="predicate", predicate="picked_up", args={"object": "can_1"}),
            ],
        ),
    )

    assert scene.goal_expr is not None
    goal_expr = scene.goal_expr

    actions = solve_goal_expr(World(scene), goal_expr)
    final_world = _apply(scene, actions)

    assert any(action.value == "pickup" for action in actions)
    assert any(action.value == "toggle" for action in actions)
    assert verify(final_world, scene.goal_expr).success is True


def test_goal_expr_and_solver_orders_dependencies_before_unlock() -> None:
    scene = _locked_can_scene(
        goal_expr=GoalExpr(
            kind="and",
            children=[
                GoalExpr(kind="predicate", predicate="unlocked", args={"door": "door_blue_1"}),
                GoalExpr(kind="predicate", predicate="has", args={"object": "key_blue_1"}),
            ],
        ),
    )

    assert scene.goal_expr is not None
    goal_expr = scene.goal_expr

    actions = solve_goal_expr(World(scene), goal_expr)
    pickup_index = next(i for i, action in enumerate(actions) if action.value == "pickup")
    toggle_index = next(i for i, action in enumerate(actions) if action.value == "toggle")

    assert pickup_index < toggle_index
    assert verify(_apply(scene, actions), goal_expr).success is True


def test_goal_expr_put_near_template_uses_pickup_and_drop() -> None:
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

    actions = solve_goal_expr(World(scene), goal_expr)
    final_world = _apply(scene, actions)
    action_names = [action.value for action in actions]

    assert "pickup" in action_names
    assert "drop" in action_names
    assert verify(final_world, goal_expr).success is True


def _locked_can_scene(*, goal_expr: GoalExpr) -> SceneSpec:
    return SceneSpec(
        name="locked_can_scene",
        seed=0,
        width=10,
        height=6,
        theme="warehouse",
        rooms=[
            RoomSpec(id="room_1", rect=(1, 1, 5, 4)),
            RoomSpec(id="room_2", rect=(5, 1, 4, 4)),
        ],
        doors=[
            DoorSpec(
                id="door_blue_1",
                position=(5, 2),
                color="blue",
                locked=True,
                connects=("room_1", "room_2"),
            )
        ],
        objects=[
            ObjectSpec(id="key_blue_1", type="key", position=(2, 2), color="blue", pickup=True),
            ObjectSpec(id="table_1", type="table", position=(7, 2)),
            ObjectSpec(id="can_1", type="can", position=(7, 2), on="table_1", pickup=True),
        ],
        agent=AgentSpec(position=(2, 3), inventory=[]),
        goal_expr=goal_expr,
        mission="solve the locked can scene",
    )


def _apply(scene: SceneSpec, actions: list[Action]) -> World:
    world = World(scene)
    for action in actions:
        world.step(action)
    return world

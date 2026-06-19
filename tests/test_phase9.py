from __future__ import annotations

from infenv.schema import AgentSpec
from infenv.schema import DoorSpec
from infenv.schema import GoalExpr
from infenv.schema import GoalSpec
from infenv.schema import GoalType
from infenv.schema import ObjectSpec
from infenv.schema import RoomSpec
from infenv.schema import SceneSpec
from infenv.validator import validate_goal_expr
from infenv.validator import validate_scene


def test_validate_goal_expr_accepts_sequence_with_memory_references() -> None:
    scene = _two_room_scene(
        goal_expr=GoalExpr(
            kind="sequence",
            children=[
                GoalExpr(kind="predicate", predicate="has", args={"cue": "key_blue_1"}),
                GoalExpr(kind="predicate", predicate="unlocked", args={"door": "door_blue_1"}),
            ],
        ),
        door_color="blue",
        key_color="blue",
    )

    goal_expr_check = validate_goal_expr(scene)
    report = validate_scene(scene)

    assert goal_expr_check.passed is True
    assert report.valid is True


def test_validate_goal_expr_accepts_object_relations_and_open_predicate() -> None:
    scene = SceneSpec(
        name="object_relations_scene",
        seed=0,
        width=8,
        height=6,
        theme="warehouse",
        rooms=[RoomSpec(id="room_1", rect=(1, 1, 6, 4))],
        doors=[],
        objects=[
            ObjectSpec(id="table_1", type="table", position=(3, 2)),
            ObjectSpec(id="can_1", type="can", position=(3, 2), on="table_1", pickup=True),
            ObjectSpec(id="box_1", type="box", position=(4, 2), pickup=True),
        ],
        agent=AgentSpec(position=(2, 2), inventory=[]),
        goal_expr=GoalExpr(
            kind="and",
            children=[
                GoalExpr(
                    kind="predicate",
                    predicate="object_near",
                    args={"cue": "can_1", "target": "table_1"},
                ),
                GoalExpr(
                    kind="predicate",
                    predicate="object_on",
                    args={"object": "can_1", "target": "table_1"},
                ),
                GoalExpr(kind="predicate", predicate="open", args={"object": "box_1"}),
            ],
        ),
        mission="check object relations",
    )

    goal_expr_check = validate_goal_expr(scene)

    assert goal_expr_check.passed is True


def test_validate_goal_expr_rejects_wrong_target_types() -> None:
    scene = SceneSpec(
        name="invalid_goal_expr_scene",
        seed=0,
        width=8,
        height=6,
        theme="warehouse",
        rooms=[RoomSpec(id="room_1", rect=(1, 1, 6, 4))],
        objects=[
            ObjectSpec(id="table_1", type="table", position=(3, 2)),
            ObjectSpec(id="key_blue_1", type="key", position=(2, 2), color="blue", pickup=True),
        ],
        agent=AgentSpec(position=(2, 3), inventory=[]),
        goal_expr=GoalExpr(
            kind="sequence",
            children=[
                GoalExpr(kind="predicate", predicate="has", args={"object": "table_1"}),
                GoalExpr(kind="predicate", predicate="unlocked", args={"door": "table_1"}),
            ],
        ),
        mission="invalid goal expr",
    )

    goal_expr_check = validate_goal_expr(scene)

    assert goal_expr_check.passed is False
    assert any("not pickupable" in message for message in goal_expr_check.messages)
    assert any("does not exist" in message for message in goal_expr_check.messages)


def test_validate_scene_accepts_custom_color_registry_values() -> None:
    scene = SceneSpec(
        name="custom_color_scene",
        seed=0,
        width=8,
        height=6,
        theme="warehouse",
        rooms=[RoomSpec(id="room_1", rect=(1, 1, 6, 4))],
        doors=[],
        objects=[
            ObjectSpec(id="key_1", type="key", position=(3, 2), color="Teal", pickup=True),
        ],
        agent=AgentSpec(position=(2, 2), inventory=[]),
        goal=GoalSpec(type=GoalType.PICKUP, target="key_1"),
    )

    report = validate_scene(scene)

    assert report.valid is True
    assert any(check.name == "Registry" for check in report.checks)


def test_validate_scene_accepts_lava_gap_with_safe_detour() -> None:
    scene = SceneSpec(
        name="lava_gap_scene",
        seed=0,
        width=8,
        height=6,
        theme="warehouse",
        rooms=[RoomSpec(id="room_1", rect=(1, 1, 6, 4))],
        doors=[],
        objects=[
            ObjectSpec(id="lava_1", type="lava", position=(3, 2)),
            ObjectSpec(id="goal_1", type="goal", position=(5, 2)),
        ],
        agent=AgentSpec(position=(2, 2), inventory=[]),
        goal=GoalSpec(type=GoalType.REACH_GOAL, target="goal_1"),
    )

    report = validate_scene(scene)

    assert report.valid is True
    assert any(check.name == "Solvability" and check.passed for check in report.checks)


def test_validate_scene_conservatively_accepts_dynamic_obstacle_scene() -> None:
    scene = SceneSpec(
        name="dynamic_obstacle_scene",
        seed=0,
        width=8,
        height=6,
        theme="warehouse",
        rooms=[RoomSpec(id="room_1", rect=(1, 1, 6, 4))],
        doors=[],
        objects=[
            ObjectSpec(
                id="moving_1",
                type="moving_obstacle",
                position=(3, 2),
                state={"velocity": [1, 0], "direction": "horizontal"},
            ),
            ObjectSpec(id="goal_1", type="goal", position=(5, 2)),
        ],
        agent=AgentSpec(position=(2, 2), inventory=[]),
        goal=GoalSpec(type=GoalType.REACH_GOAL, target="goal_1"),
    )

    report = validate_scene(scene)

    assert report.valid is True
    solvability = next(check for check in report.checks if check.name == "Solvability")
    assert solvability.passed is True
    assert any("conservatively" in message for message in solvability.messages)


def _two_room_scene(
    *,
    goal: GoalSpec | None = None,
    goal_expr: GoalExpr | None = None,
    door_color: str = "blue",
    key_color: str = "blue",
) -> SceneSpec:
    return SceneSpec(
        name="two_room_scene",
        seed=0,
        width=10,
        height=6,
        theme="warehouse",
        rooms=[
            RoomSpec(id="room_1", rect=(1, 1, 4, 4)),
            RoomSpec(id="room_2", rect=(5, 1, 4, 4)),
        ],
        doors=[
            DoorSpec(
                id="door_blue_1",
                position=(4, 2),
                color=door_color,
                locked=True,
                connects=("room_1", "room_2"),
            )
        ],
        objects=[
            ObjectSpec(id="key_blue_1", type="key", position=(2, 2), color=key_color, pickup=True),
            ObjectSpec(id="table_1", type="table", position=(7, 2)),
            ObjectSpec(id="can_1", type="can", position=(7, 2), on="table_1", pickup=True),
        ],
        agent=AgentSpec(position=(2, 3), inventory=[]),
        goal=goal,
        goal_expr=goal_expr,
        mission="two room task",
    )

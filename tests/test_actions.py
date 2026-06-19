from __future__ import annotations

from infenv.actions import (
    Controller2DAction,
    Controller3DAction,
    GridAction,
    controller_2d_to_grid,
    controller_3d_to_grid_stub,
    normalize_action,
)


def test_controller_2d_horizontal_maps_to_right() -> None:
    assert controller_2d_to_grid(Controller2DAction(move_x=1.0)) == GridAction("RIGHT")


def test_controller_2d_negative_vertical_maps_to_up() -> None:
    assert controller_2d_to_grid(Controller2DAction(move_y=-1.0)) == GridAction("UP")


def test_controller_2d_pickup_overrides_motion() -> None:
    assert controller_2d_to_grid(Controller2DAction(move_x=1.0, pickup=True)) == GridAction(
        "PICKUP"
    )


def test_controller_2d_interact_maps_to_toggle() -> None:
    assert controller_2d_to_grid(Controller2DAction(interact=True)) == GridAction("TOGGLE")


def test_normalize_action_accepts_strings_and_controller_actions() -> None:
    assert normalize_action("wait") == GridAction("WAIT")
    assert normalize_action(Controller2DAction(drop=True)) == GridAction("DROP")
    assert normalize_action(Controller3DAction(move_forward=1.0)) == GridAction("UP")

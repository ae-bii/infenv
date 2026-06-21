from __future__ import annotations

from infenv.controller import ControllerAction
from infenv.controller_adapter import MiniGridControllerAdapter


def test_controller_forward_maps_to_forward() -> None:
    adapter = MiniGridControllerAdapter()

    assert adapter.translate(ControllerAction(move_forward=1.0)) == "forward"


def test_mouse_delta_maps_to_turn() -> None:
    adapter = MiniGridControllerAdapter()

    assert adapter.translate(ControllerAction(mouse_delta_x=1.0)) == "right"
    assert adapter.translate(ControllerAction(mouse_delta_x=-1.0)) == "left"


def test_backward_queues_turn_turn_forward() -> None:
    adapter = MiniGridControllerAdapter()

    assert adapter.translate(ControllerAction(move_backward=1.0)) == "right"
    assert adapter.translate(ControllerAction()) == "right"
    assert adapter.translate(ControllerAction()) == "forward"


def test_idle_fallback_defaults_to_left() -> None:
    adapter = MiniGridControllerAdapter()

    assert adapter.translate(ControllerAction()) == "left"

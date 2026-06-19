from __future__ import annotations

from infenv.registry import DEFAULT_COLORS
from infenv.registry import GOAL_DEFS
from infenv.registry import OBJECT_DEFS
from infenv.registry import get_goal_def
from infenv.registry import get_object_def
from infenv.registry import is_known_color
from infenv.registry import is_known_object_type


def test_color_registry_exposes_preferred_palette() -> None:
    assert DEFAULT_COLORS[:4] == ("red", "blue", "green", "yellow")
    assert "purple" in DEFAULT_COLORS
    assert is_known_color("Purple") is True


def test_object_registry_exposes_supported_mechanics() -> None:
    assert OBJECT_DEFS["door"].lockable is True
    assert OBJECT_DEFS["can"].pickupable is True
    assert OBJECT_DEFS["moving_obstacle"].dangerous is True
    assert get_object_def("switch") is not None
    assert is_known_object_type("lava") is True


def test_goal_registry_exposes_supported_goals() -> None:
    assert GOAL_DEFS["place_object"].needs_required_item is True
    assert get_goal_def("reach_goal") is not None

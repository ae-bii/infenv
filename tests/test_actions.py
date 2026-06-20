from __future__ import annotations

import pytest

from infenv.actions import MINIGRID_ACTIONS, action_name, normalize_action


def test_normalize_action_and_action_name() -> None:
    assert normalize_action("forward") == MINIGRID_ACTIONS["forward"]
    assert normalize_action(5) == 5
    assert action_name("RIGHT") == "right"
    assert action_name(3) == "pickup"


def test_normalize_action_rejects_invalid_values() -> None:
    with pytest.raises(ValueError):
        normalize_action("not-an-action")

from __future__ import annotations

from infenv.actions import GridAction
from infenv.policies import RandomPolicy


def test_random_policy_returns_only_valid_grid_actions() -> None:
    policy = RandomPolicy(seed=0)
    policy.reset({"goal": {"type": "pickup", "target": "can_1"}})

    for _ in range(50):
        action = policy.act({})
        assert isinstance(action, GridAction)
        assert action.name in {
            "UP",
            "DOWN",
            "LEFT",
            "RIGHT",
            "PICKUP",
            "TOGGLE",
            "WAIT",
        }

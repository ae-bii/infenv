from __future__ import annotations

import numpy as np

from infenv.actions import GridAction
from infenv.policies import VisionPolicyStub


def test_vision_policy_stub_consumes_rgb_observations() -> None:
    policy = VisionPolicyStub()
    policy.reset({"goal": {"type": "pickup", "target": "can_1"}})

    action = policy.act({"rgb": np.zeros((4, 4, 3), dtype=np.uint8)})

    assert action == GridAction("RIGHT")

from __future__ import annotations

import numpy as np

from infenv.actions import VALID_ACTION_NAMES
from infenv.policies.pixel_policy import PixelStubPolicy


def test_pixel_stub_policy_returns_valid_minigrid_action() -> None:
    policy = PixelStubPolicy()
    frame = np.zeros((4, 4, 3), dtype=np.uint8)

    policy.reset({"mission": "demo"})
    action = policy.act(None, info={"rendered_frame": frame})

    assert action in VALID_ACTION_NAMES
    assert policy.last_controller_action is not None
    assert policy.last_translated_action == action
    assert "pixel stub controller" in (policy.last_reason or "")

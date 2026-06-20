from __future__ import annotations

import numpy as np

from infenv.observation_text import make_text_observation


def test_make_text_observation_handles_dict_and_array() -> None:
    text = make_text_observation(
        {"image": np.zeros((7, 7, 3), dtype=np.uint8), "direction": 1, "mission": "pick up"},
        {"mission": "pick up", "env_id": "MiniGrid-Empty-8x8-v0", "template": "empty"},
        last_action="forward",
        last_reward=1.0,
        step=2,
    )

    assert "Mission: pick up" in text
    assert "Environment: MiniGrid-Empty-8x8-v0" in text
    assert "Valid actions:" in text
    assert "forward" in text

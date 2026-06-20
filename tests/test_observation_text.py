from __future__ import annotations

import numpy as np

from infenv.observation_text import make_navigator_prompt
from infenv.observation_text import make_text_observation


def test_make_text_observation_handles_dict_and_array() -> None:
    text = make_text_observation(
        {
            "image": np.zeros((7, 7, 3), dtype=np.uint8),
            "direction": 1,
            "mission": "pick up",
        },
        {
            "mission": "pick up",
            "env_id": "MiniGrid-Empty-8x8-v0",
            "template": "empty",
            "agent_position": (2, 3),
            "direction": 1,
            "front_position": (3, 3),
            "front_cell": {
                "type": "goal",
                "color": "green",
                "is_open": False,
                "is_locked": False,
                "can_pickup": False,
            },
            "inventory": ["key"],
            "carrying": "key",
            "task": {
                "template": "door_key",
                "goal": {
                    "kind": "sequence",
                    "text": "Pick up the key, unlock the door, and reach the goal.",
                },
            },
            "grid_objects": [
                {
                    "x": 1,
                    "y": 2,
                    "type": "key",
                    "color": "yellow",
                    "is_open": False,
                    "is_locked": False,
                    "can_pickup": True,
                },
            ],
        },
        last_action="forward",
        last_reward=1.0,
        step=2,
    )

    assert "Mission: pick up" in text
    assert "Environment: MiniGrid-Empty-8x8-v0" in text
    assert "Agent position: (2, 3)" in text
    assert "Direction: 1 (south)" in text
    assert "Direction mapping: 0=east, 1=south, 2=west, 3=north" in text
    assert "Front position: (3, 3)" in text
    assert "Front cell: type=goal" in text
    assert "Carrying: key" in text
    assert "Inventory: key" in text
    assert "goal: kind=sequence" in text
    assert "Visible objects:" in text
    assert "key at (1, 2)" in text
    assert "Valid actions:" in text
    assert "forward" in text


def test_make_navigator_prompt_filters_wall_dump() -> None:
    prompt = make_navigator_prompt(
        {
            "image": np.zeros((7, 7, 3), dtype=np.uint8),
            "direction": 1,
            "mission": "pick up",
        },
        {
            "mission": "pick up",
            "env_id": "MiniGrid-Empty-8x8-v0",
            "template": "empty",
            "agent_position": (2, 3),
            "direction": 1,
            "front_position": (3, 3),
            "front_cell": {
                "type": "goal",
                "color": "green",
                "is_open": False,
                "is_locked": False,
                "can_pickup": False,
            },
            "inventory": ["key"],
            "carrying": "key",
            "task": {
                "template": "door_key",
                "goal": {
                    "kind": "sequence",
                    "text": "Pick up the key, unlock the door, and reach the goal.",
                },
            },
            "grid_objects": [
                {
                    "x": 0,
                    "y": 0,
                    "type": "wall",
                    "color": "grey",
                    "is_open": False,
                    "is_locked": False,
                    "can_pickup": False,
                },
                {
                    "x": 1,
                    "y": 2,
                    "type": "key",
                    "color": "yellow",
                    "is_open": False,
                    "is_locked": False,
                    "can_pickup": True,
                },
                {
                    "x": 2,
                    "y": 1,
                    "type": "door",
                    "color": "yellow",
                    "is_open": False,
                    "is_locked": True,
                    "can_pickup": False,
                },
                {
                    "x": 3,
                    "y": 3,
                    "type": "goal",
                    "color": "green",
                    "is_open": False,
                    "is_locked": False,
                    "can_pickup": False,
                },
            ],
        },
        last_action="forward",
        last_reward=1.0,
        step=2,
    )

    assert "Mission: pick up" in prompt
    assert "Last action: forward" in prompt
    assert "Relevant objects:" in prompt
    assert "wall at" not in prompt
    assert "key at (1, 2)" in prompt
    assert "door at (2, 1)" in prompt
    assert "goal at (3, 3)" in prompt
    assert "Valid actions:" in prompt

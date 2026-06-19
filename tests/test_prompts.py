from __future__ import annotations

from pathlib import Path

import yaml


def test_minigrid_style_prompt_fixture_has_expected_cases() -> None:
    prompts_path = Path(__file__).resolve().parents[1] / "prompts" / "minigrid_style_prompts.yaml"
    payload = yaml.safe_load(prompts_path.read_text(encoding="utf-8"))

    assert isinstance(payload, list)
    assert [entry["name"] for entry in payload] == [
        "empty_goal",
        "door_key_red",
        "unlock_pickup_blue_ball",
        "four_rooms_goto_yellow_box",
        "fetch_purple_ball",
        "put_red_ball_near_blue_box",
        "red_then_blue_door",
        "lava_gap",
        "crossing",
        "dynamic_obstacles",
        "key_corridor",
        "blocked_unlock_pickup",
        "memory",
        "playground",
    ]
    assert all(entry["prompt"] for entry in payload)

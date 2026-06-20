from __future__ import annotations

from infenv.catalog import get_template, list_env_ids, list_templates


def test_catalog_lists_templates_and_envs() -> None:
    templates = list_templates()
    env_ids = list_env_ids()

    assert "door_key" in templates
    assert "four_rooms" in templates
    assert "MiniGrid-FourRooms-v0" in env_ids
    assert "MiniGrid-DoorKey-8x8-v0" in env_ids


def test_get_template_returns_expected_metadata() -> None:
    info = get_template("door_key")

    assert info.name == "door_key"
    assert "locked door" in info.description.lower()
    assert "MiniGrid-DoorKey-8x8-v0" in info.env_ids

from __future__ import annotations

from pathlib import Path

import numpy as np

from infenv.rl import SeedFamilyImageEnv
from infenv.rl import compile_seed_family
from infenv.rl import evaluate_model
from infenv.rl import extract_image_observation
from infenv.rl import image_observation_space
from infenv.specs import ResolvedEnvSpec
from infenv.specs import TaskSpec


def test_extract_image_observation_returns_image_tensor() -> None:
    obs = {
        "image": np.zeros((8, 8, 3), dtype=np.uint8),
        "direction": 0,
        "mission": "demo",
    }

    image = extract_image_observation(obs)
    space = image_observation_space(obs)

    assert image.shape == (8, 8, 3)
    assert image.dtype == np.uint8
    assert space.shape == (8, 8, 3)
    assert space.dtype == np.uint8


def test_seed_family_env_reuses_precompiled_specs_and_rotates_seeds() -> None:
    task_zero = TaskSpec(prompt="room", mission="room", template="empty", seed=0, size=8)
    task_one = TaskSpec(prompt="room", mission="room", template="empty", seed=1, size=8)
    spec_zero = ResolvedEnvSpec(
        env_id="MiniGrid-Empty-8x8-v0",
        kwargs={},
        template="empty",
        mission="room",
        seed=0,
        task=task_zero,
    )
    spec_one = ResolvedEnvSpec(
        env_id="MiniGrid-Empty-8x8-v0",
        kwargs={},
        template="empty",
        mission="room",
        seed=1,
        task=task_one,
    )
    env = SeedFamilyImageEnv([spec_zero, spec_one])

    try:
        _, info_zero = env.reset()
        _, info_one = env.reset()
        _, info_zero_again = env.reset()
    finally:
        env.close()

    assert info_zero["seed"] == 0
    assert info_one["seed"] == 1
    assert info_zero_again["seed"] == 0


def test_compile_seed_family_precompiles_multiple_specs_with_mock(tmp_path: Path) -> None:
    specs = compile_seed_family(
        prompt="Create a room with several objects. Pick up the target object.",
        seeds=[0, 1],
        llm_provider="mock",
        planner_model="mock-model",
        save_dir=tmp_path,
    )

    assert len(specs) == 2
    assert all(spec.template == "fetch" for spec in specs)
    assert (tmp_path / "compiled_specs" / "manifest.json").exists()
    assert (tmp_path / "compiled_specs" / "seed_0" / "resolved_env_spec.json").exists()
    assert (tmp_path / "compiled_specs" / "seed_1" / "resolved_env_spec.json").exists()


def test_compile_seed_family_reuses_cached_specs(tmp_path: Path, monkeypatch) -> None:
    first = compile_seed_family(
        prompt="Create a room with several objects. Pick up the target object.",
        seeds=[0, 1],
        llm_provider="mock",
        planner_model="mock-model",
        save_dir=tmp_path,
    )

    def exploding_make_planner(*args, **kwargs):
        del args, kwargs
        raise AssertionError("cached compile should not call the planner again")

    monkeypatch.setattr("infenv.rl.make_planner", exploding_make_planner)

    second = compile_seed_family(
        prompt="Create a room with several objects. Pick up the target object.",
        seeds=[0, 1],
        llm_provider="mock",
        planner_model="mock-model",
        save_dir=tmp_path,
    )

    assert [spec.model_dump(mode="json") for spec in first] == [
        spec.model_dump(mode="json") for spec in second
    ]


def test_evaluate_model_uses_flattened_observations() -> None:
    task = TaskSpec(prompt="room", mission="room", template="empty", seed=0, size=8)
    spec = ResolvedEnvSpec(
        env_id="MiniGrid-Empty-8x8-v0",
        kwargs={},
        template="empty",
        mission="room",
        seed=0,
        task=task,
    )

    class FakeModel:
        def predict(self, obs, deterministic=True):
            del deterministic
            assert obs.shape == (192,)
            return 6, None

    metrics = evaluate_model(FakeModel(), [spec], episodes=1)

    assert metrics["episodes"] == 1.0

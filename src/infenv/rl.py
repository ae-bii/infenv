"""Generic Gym helpers for InfEnv-trained RL workflows."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from typing import Sequence

import gymnasium as gym
import numpy as np

from infenv.artifacts import write_json
from infenv.compiler import compile_task
from infenv.llm import default_planner_model
from infenv.llm import make_llm_client
from infenv.planner import make_planner
from infenv.runtime import MiniGridRuntime
from infenv.specs import ResolvedEnvSpec


class SeedFamilyImageEnv(gym.Env[np.ndarray, int]):
    """Cycle through precompiled MiniGrid specs and expose image observations only."""

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, specs: Sequence[ResolvedEnvSpec]):
        if not specs:
            raise ValueError("at least one resolved spec is required")
        self._specs = list(specs)
        self._index = 0
        self._runtime: MiniGridRuntime | None = None

        sample_runtime = MiniGridRuntime(self._specs[0], obs_mode="symbolic")
        try:
            sample_obs, _ = sample_runtime.reset()
            self.observation_space = image_observation_space(sample_obs)
            self.action_space = sample_runtime.action_space
        finally:
            sample_runtime.close()

        for spec in self._specs[1:]:
            runtime = MiniGridRuntime(spec, obs_mode="symbolic")
            try:
                obs, _ = runtime.reset()
                current_space = image_observation_space(obs)
                if current_space.shape != self.observation_space.shape:
                    raise ValueError(
                        "all compiled specs must share the same image observation shape"
                    )
                if runtime.action_space.n != self.action_space.n:
                    raise ValueError("all compiled specs must share the same action space")
            finally:
                runtime.close()

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        del options
        super().reset(seed=seed)
        if self._runtime is not None:
            self._runtime.close()
        spec = self._specs[self._index % len(self._specs)]
        self._index += 1
        self._runtime = MiniGridRuntime(spec, obs_mode="symbolic")
        obs, info = self._runtime.reset(seed=seed)
        return extract_image_observation(obs), info

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._runtime is None:
            raise RuntimeError("reset must be called before step")
        obs, reward, terminated, truncated, info = self._runtime.step(int(action))
        return extract_image_observation(obs), reward, terminated, truncated, info

    def render(self) -> Any:
        if self._runtime is None:
            return None
        return self._runtime.render()

    def close(self) -> None:
        if self._runtime is not None:
            self._runtime.close()
            self._runtime = None


def extract_image_observation(obs: Any) -> np.ndarray:
    if not isinstance(obs, dict) or "image" not in obs:
        raise ValueError("expected a dict observation containing an image field")
    image = np.asarray(obs["image"], dtype=np.uint8)
    if image.ndim != 3:
        raise ValueError("expected image observation with shape (H, W, C)")
    return image


def image_observation_space(obs: Any) -> gym.spaces.Box:
    image = extract_image_observation(obs)
    return gym.spaces.Box(low=0, high=255, shape=image.shape, dtype=np.uint8)


def compile_seed_family(
    *,
    prompt: str,
    seeds: Sequence[int],
    llm_provider: str,
    planner_model: str | None = None,
    save_dir: Path,
) -> list[ResolvedEnvSpec]:
    planner_model = planner_model or default_planner_model()
    specs_dir = save_dir / "compiled_specs"
    specs_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = specs_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("prompt") == prompt
            and manifest.get("seeds") == list(seeds)
            and manifest.get("llm_provider") == llm_provider
            and manifest.get("planner_model") == planner_model
        ):
            return _load_compiled_specs(specs_dir, seeds)

    llm = make_llm_client(llm_provider, planner_model, role="planner")
    planner = make_planner(llm_provider, llm)
    specs: list[ResolvedEnvSpec] = []
    for seed in seeds:
        task = planner.plan(prompt, seed=seed)
        resolved = compile_task(task)
        seed_dir = specs_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        write_json(seed_dir / "task_spec.json", task)
        write_json(seed_dir / "resolved_env_spec.json", resolved)
        specs.append(resolved)

    write_json(
        manifest_path,
        {
            "prompt": prompt,
            "seeds": list(seeds),
            "llm_provider": llm_provider,
            "planner_model": planner_model,
            "count": len(specs),
        },
    )
    return specs


def evaluate_model(model, specs: Sequence[ResolvedEnvSpec], *, episodes: int) -> dict[str, float]:
    if episodes <= 0:
        return {"episodes": 0.0, "avg_reward": 0.0, "success_rate": 0.0}

    env = gym.wrappers.FlattenObservation(SeedFamilyImageEnv(specs))
    rewards: list[float] = []
    successes = 0
    try:
        for _ in range(episodes):
            obs, _ = env.reset()
            terminated = False
            truncated = False
            total_reward = 0.0
            while not terminated and not truncated:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(int(action))
                total_reward += float(reward)
            rewards.append(total_reward)
            successes += int(bool(info.get("success")))
    finally:
        env.close()

    return {
        "episodes": float(episodes),
        "avg_reward": sum(rewards) / len(rewards),
        "success_rate": successes / episodes,
    }


def _load_compiled_specs(specs_dir: Path, seeds: Sequence[int]) -> list[ResolvedEnvSpec]:
    specs: list[ResolvedEnvSpec] = []
    for seed in seeds:
        spec_path = specs_dir / f"seed_{seed}" / "resolved_env_spec.json"
        specs.append(ResolvedEnvSpec.model_validate_json(spec_path.read_text(encoding="utf-8")))
    return specs

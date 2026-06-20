"""MiniGrid runtime wrapper."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import minigrid  # noqa: F401

from infenv.actions import normalize_action
from infenv.specs import ResolvedEnvSpec

try:  # pragma: no cover - the import is exercised in integration tests when available.
    from minigrid.wrappers import (
        FullyObsWrapper,
        ImgObsWrapper,
        RGBImgObsWrapper,
        RGBImgPartialObsWrapper,
    )
except ModuleNotFoundError as exc:  # pragma: no cover
    raise RuntimeError("minigrid package is missing. Run: uv sync") from exc


class MiniGridRuntime:
    """Instantiate and step a concrete MiniGrid environment."""

    def __init__(
        self,
        spec: ResolvedEnvSpec,
        *,
        obs_mode: str = "text",
        render_mode: str = "rgb_array",
    ):
        self.spec = spec
        self.obs_mode = obs_mode
        self.render_mode = render_mode
        self.env = self._make_env()

    def _make_env(self):
        if self.spec.env_id is None:
            raise ValueError("MiniGrid runtime requires env_id")

        env = gym.make(
            self.spec.env_id,
            render_mode=self.render_mode,
            **self.spec.kwargs,
        )

        if self.obs_mode == "symbolic":
            env = FullyObsWrapper(env)
        elif self.obs_mode == "rgb":
            env = RGBImgObsWrapper(env)
        elif self.obs_mode == "multimodal":
            env = RGBImgPartialObsWrapper(env)
        elif self.obs_mode == "text":
            pass
        else:
            raise ValueError(f"unsupported obs_mode: {self.obs_mode}")

        if self.obs_mode == "text":
            return env

        if self.obs_mode == "symbolic":
            return env

        if self.obs_mode == "rgb":
            return env

        return env

    @property
    def action_space(self):
        return self.env.action_space

    @property
    def observation_space(self):
        return self.env.observation_space

    def reset(self, seed: int | None = None) -> tuple[Any, dict[str, Any]]:
        actual_seed = self.spec.seed if seed is None else seed
        self.spec = self.spec.model_copy(update={"seed": actual_seed})
        obs, info = self.env.reset(seed=actual_seed)
        return obs, self._augment_info(info)

    def step(self, action: int | str):
        normalized = normalize_action(action)
        obs, reward, terminated, truncated, info = self.env.step(normalized)
        return obs, float(reward), bool(terminated), bool(truncated), self._augment_info(info)

    def render(self):
        return self.env.render()

    def close(self) -> None:
        self.env.close()

    def _augment_info(self, info: dict[str, Any]) -> dict[str, Any]:
        unwrapped = self.env.unwrapped
        agent_position = getattr(unwrapped, "agent_pos", None)
        if agent_position is not None:
            agent_position = tuple(agent_position)
        carrying = getattr(unwrapped, "carrying", None)
        inventory = []
        if carrying is not None:
            item_type = getattr(carrying, "type", None)
            inventory = [item_type if item_type is not None else str(carrying)]
        return {
            **info,
            "backend": "minigrid",
            "env_id": self.spec.env_id,
            "template": self.spec.template,
            "mission": self.spec.mission,
            "seed": self.spec.seed,
            "agent_position": agent_position,
            "direction": int(getattr(unwrapped, "agent_dir", 0)),
            "step_count": getattr(unwrapped, "step_count", None),
            "inventory": inventory,
            "carrying": inventory[0] if inventory else None,
            "task": self.spec.task.model_dump(mode="json"),
        }

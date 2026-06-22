"""MiniGrid runtime wrapper."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
from infenv.actions import normalize_action
from infenv.pygame_compat import suppress_pygame_pkg_resources_warning
from infenv.specs import ResolvedEnvSpec

with suppress_pygame_pkg_resources_warning():  # pragma: no cover - import side effect only.
    from infenv.custom_env import SynthMiniGridEnv

try:  # pragma: no cover - the import is exercised in integration tests when available.
    with suppress_pygame_pkg_resources_warning():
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
        if self.spec.scene is not None:
            env = SynthMiniGridEnv(
                self.spec.scene,
                mission=self.spec.mission,
                render_mode=self.render_mode,
            )
        else:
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
        agent_position_tuple: tuple[int, int] | None = None
        if agent_position is not None:
            agent_position_tuple = (int(agent_position[0]), int(agent_position[1]))
        direction = int(getattr(unwrapped, "agent_dir", 0))
        carrying = getattr(unwrapped, "carrying", None)
        inventory = []
        if carrying is not None:
            item_type = getattr(carrying, "type", None)
            inventory = [item_type if item_type is not None else str(carrying)]
        grid_snapshot = _grid_snapshot(unwrapped)
        front_position = _front_position(agent_position_tuple, direction)
        front_cell = None
        if front_position is not None:
            front_cell = _cell_at(grid_snapshot, front_position[0], front_position[1])
        return {
            **info,
            "backend": "minigrid",
            "env_id": self.spec.env_id,
            "template": self.spec.template,
            "mission": self.spec.mission,
            "env_mission": getattr(unwrapped, "mission", self.spec.mission),
            "seed": self.spec.seed,
            "agent_position": agent_position_tuple,
            "direction": direction,
            "step_count": getattr(unwrapped, "step_count", None),
            "inventory": inventory,
            "carrying": inventory[0] if inventory else None,
            "grid_width": grid_snapshot["width"],
            "grid_height": grid_snapshot["height"],
            "grid_cells": grid_snapshot["cells"],
            "grid_objects": grid_snapshot["objects"],
            "front_position": front_position,
            "front_cell": front_cell,
            "task": self.spec.task.model_dump(mode="json"),
        }


def _grid_snapshot(unwrapped) -> dict[str, Any]:
    width = int(getattr(unwrapped, "width"))
    height = int(getattr(unwrapped, "height"))
    cells: list[list[dict[str, Any] | None]] = []
    objects: list[dict[str, Any]] = []

    for y in range(height):
        row: list[dict[str, Any] | None] = []
        for x in range(width):
            descriptor = _describe_cell(unwrapped.grid.get(x, y))
            row.append(descriptor)
            if descriptor is not None:
                objects.append({"x": x, "y": y, **descriptor})
        cells.append(row)

    return {"width": width, "height": height, "cells": cells, "objects": objects}


def _describe_cell(cell) -> dict[str, Any] | None:
    if cell is None:
        return None
    return {
        "type": getattr(cell, "type", type(cell).__name__.lower()),
        "color": getattr(cell, "color", None),
        "is_open": bool(getattr(cell, "is_open", False)),
        "is_locked": bool(getattr(cell, "is_locked", False)),
        "can_pickup": bool(getattr(cell, "can_pickup", lambda: False)()),
    }


def _front_position(
    agent_position: tuple[int, int] | None,
    direction: int,
) -> tuple[int, int] | None:
    if agent_position is None:
        return None
    dx, dy = _DIR_TO_VEC[direction % 4]
    return (agent_position[0] + dx, agent_position[1] + dy)


def _cell_at(
    grid_snapshot: dict[str, Any],
    x: int,
    y: int,
) -> dict[str, Any] | None:
    if x < 0 or y < 0:
        return None
    height = int(grid_snapshot["height"])
    width = int(grid_snapshot["width"])
    if x >= width or y >= height:
        return None
    return grid_snapshot["cells"][y][x]


_DIR_TO_VEC = {
    0: (1, 0),
    1: (0, 1),
    2: (-1, 0),
    3: (0, -1),
}

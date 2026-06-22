"""Custom MiniGrid environment support for synthesized scenes."""

from __future__ import annotations

from infenv.pygame_compat import suppress_pygame_pkg_resources_warning
from infenv.specs import CustomSceneSpec
from infenv.specs import SceneObjectSpec

with suppress_pygame_pkg_resources_warning():  # pragma: no cover - import side effect only.
    from minigrid.core.grid import Grid
    from minigrid.core.mission import MissionSpace
    from minigrid.core.world_object import Ball
    from minigrid.core.world_object import Box
    from minigrid.core.world_object import Door
    from minigrid.core.world_object import Goal
    from minigrid.core.world_object import Key
    from minigrid.core.world_object import Lava
    from minigrid.core.world_object import Wall
    from minigrid.minigrid_env import MiniGridEnv


class SynthMiniGridEnv(MiniGridEnv):
    """A MiniGrid environment instantiated from a custom scene spec."""

    def __init__(self, scene: CustomSceneSpec, *, mission: str, render_mode: str = "rgb_array"):
        self.scene = scene
        self._mission_text = mission
        super().__init__(
            mission_space=MissionSpace(mission_func=lambda: mission),
            width=scene.width,
            height=scene.height,
            max_steps=scene.max_steps or max(scene.width * scene.height * 4, 64),
            render_mode=render_mode,
        )

    def _gen_grid(self, width: int, height: int) -> None:
        self.grid = Grid(width, height)
        self.grid.wall_rect(0, 0, width, height)

        for item in self.scene.objects:
            self.put_obj(_make_world_object(item), item.x, item.y)

        self.agent_pos = tuple(self.scene.agent_pos)
        self.agent_dir = int(self.scene.agent_dir) % 4
        self.mission = self._mission_text


def _make_world_object(item: SceneObjectSpec):
    color = item.color or "grey"
    if item.type == "wall":
        return Wall(color)
    if item.type == "goal":
        return Goal()
    if item.type == "lava":
        return Lava()
    if item.type == "key":
        return Key(item.color or "yellow")
    if item.type == "door":
        return Door(
            item.color or "yellow",
            is_open=bool(item.is_open),
            is_locked=bool(item.is_locked),
        )
    if item.type == "ball":
        return Ball(item.color or "blue")
    if item.type == "box":
        return Box(item.color or "brown")
    raise ValueError(f"unsupported custom object type: {item.type}")

from __future__ import annotations

from infenv.runtime import MiniGridRuntime
from infenv.specs import ResolvedEnvSpec, TaskSpec


def test_minigrid_runtime_reset_step_and_render() -> None:
    task = TaskSpec(
        prompt="make an empty room",
        mission="make an empty room",
        template="empty",
        size=8,
    )
    spec = ResolvedEnvSpec(
        env_id="MiniGrid-Empty-8x8-v0",
        kwargs={},
        template="empty",
        mission="make an empty room",
        seed=0,
        task=task,
    )
    env = MiniGridRuntime(spec, obs_mode="text")

    try:
        obs, info = env.reset()
        assert info["env_id"] == "MiniGrid-Empty-8x8-v0"
        assert info["template"] == "empty"
        assert info["task"]["template"] == "empty"
        assert info["inventory"] == []
        assert obs is not None

        step_obs, reward, terminated, truncated, step_info = env.step("forward")
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert step_info["env_id"] == "MiniGrid-Empty-8x8-v0"
        assert step_obs is not None

        frame = env.render()
        assert frame is not None
    finally:
        env.close()

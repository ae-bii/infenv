from __future__ import annotations

from infenv.runtime import MiniGridRuntime
from infenv.compiler import compile_task
from infenv.specs import CustomSceneSpec, ResolvedEnvSpec, SceneObjectSpec, TaskSpec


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
        assert isinstance(info["env_mission"], str)
        assert info["grid_width"] == 8
        assert info["grid_height"] == 8
        assert isinstance(info["grid_cells"], list)
        assert isinstance(info["grid_objects"], list)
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


def test_minigrid_runtime_supports_custom_scene_specs() -> None:
    task = TaskSpec(
        prompt="Make an obstructed maze",
        mission="Make an obstructed maze",
        template="custom",
        use_custom_layout=True,
    )
    scene = CustomSceneSpec(
        width=7,
        height=7,
        agent_pos=(1, 1),
        objects=[
            SceneObjectSpec(type="goal", x=5, y=5),
            SceneObjectSpec(type="wall", x=3, y=2),
            SceneObjectSpec(type="wall", x=3, y=3),
            SceneObjectSpec(type="wall", x=3, y=4),
        ],
    )
    spec = ResolvedEnvSpec(
        env_id="MiniGrid-Custom-v0",
        kwargs={},
        template="custom",
        mission="Make an obstructed maze",
        seed=0,
        task=task,
        scene=scene,
    )
    env = MiniGridRuntime(spec, obs_mode="text")

    try:
        _, info = env.reset()
        assert info["env_id"] == "MiniGrid-Custom-v0"
        assert info["template"] == "custom"
        assert info["grid_width"] == 7
        assert any(obj["type"] == "goal" for obj in info["grid_objects"])
    finally:
        env.close()


def test_minigrid_runtime_exposes_custom_locked_door_goal_metadata() -> None:
    task = TaskSpec(
        prompt="generate an environment with a maze and locked doors with keys",
        mission="generate an environment with a maze and locked doors with keys",
        template="custom",
        use_custom_layout=True,
        colors=["red"],
    )
    spec = compile_task(task)
    env = MiniGridRuntime(spec, obs_mode="text")

    try:
        _, info = env.reset()
        objects = info["grid_objects"]
        assert info["task"]["goal"]["kind"] == "sequence"
        assert any(obj["type"] == "key" and obj["color"] == "red" for obj in objects)
        assert any(
            obj["type"] == "door" and obj["color"] == "red" and obj["is_locked"] for obj in objects
        )
        assert any(obj["type"] == "goal" for obj in objects)
    finally:
        env.close()


def test_minigrid_runtime_supports_composed_door_key_lava_crossing_scene() -> None:
    task = TaskSpec(
        prompt="generate a 9x9 env with a door key task and lava crossing",
        mission="generate a 9x9 env with a door key task and lava crossing",
        template="custom",
        width=9,
        height=9,
        features=["door_key", "lava_crossing"],
        use_custom_layout=True,
    )
    spec = compile_task(task)
    env = MiniGridRuntime(spec, obs_mode="text")

    try:
        _, info = env.reset()
        objects = info["grid_objects"]
        assert info["task"]["features"] == ["door_key", "lava_crossing"]
        assert info["task"]["goal"]["kind"] == "sequence"
        assert any(obj["type"] == "key" for obj in objects)
        assert any(obj["type"] == "door" and obj["is_locked"] for obj in objects)
        assert any(obj["type"] == "lava" for obj in objects)
        assert any(obj["type"] == "goal" for obj in objects)
    finally:
        env.close()


def test_minigrid_runtime_supports_explicit_dimension_lava_crossing_scene() -> None:
    task = TaskSpec(
        prompt="make 10x10 room with lava and navigate to the goal on the other side",
        mission="make 10x10 room with lava and navigate to the goal on the other side",
        template="crossing",
        size=10,
    )
    spec = compile_task(task)
    env = MiniGridRuntime(spec, obs_mode="text")

    try:
        _, info = env.reset()
        objects = info["grid_objects"]
        assert info["task"]["features"] == ["lava_crossing"]
        assert info["task"]["goal"]["kind"] == "sequence"
        assert info["grid_width"] == 10
        assert info["grid_height"] == 10
        assert any(obj["type"] == "lava" for obj in objects)
        assert any(obj["type"] == "goal" for obj in objects)
    finally:
        env.close()

"""Standard policy-attachable environment wrapper."""

from __future__ import annotations

from pathlib import Path

from infenv.actions import to_world_action
from infenv.actions import to_world_action
from infenv.generator import write_scene_artifacts
from infenv.observations import make_observation
from infenv.renderer import play_scene
from infenv.rewards import compute_reward
from infenv.schema import SceneSpec
from infenv.verifier import verify
from infenv.world import World


class InfEnv:
    """Gymnasium-style wrapper around the gridworld runtime."""

    def __init__(
        self,
        scene_spec: SceneSpec,
        obs_mode: str = "symbolic",
        reward_mode: str = "sparse",
        max_steps: int = 500,
        obs_radius: int = 5,
    ):
        self.scene_spec = SceneSpec.model_validate(scene_spec.model_dump())
        self.obs_mode = obs_mode
        self.reward_mode = reward_mode
        self.max_steps = max_steps
        self.obs_radius = obs_radius
        self.world = World(self.scene_spec)
        self._reward_event_index = 0

    def reset(self, seed: int | None = None):
        """Reset the wrapped world and return the initial observation and info."""
        if seed is not None:
            self.scene_spec = self.scene_spec.model_copy(update={"seed": seed})
        self.world = World(self.scene_spec)
        self._reward_event_index = 0
        return self._observation(), self._info(terminated=False, truncated=False)

    def step(self, action):
        """Advance one step and return Gymnasium-style transition data."""
        normalized_action = self._normalize_action(action)
        self.world.step(normalized_action)
        new_events = self.world.event_log[self._reward_event_index :]
        self._reward_event_index = len(self.world.event_log)

        terminated = self.world.success
        truncated = self.world.step_count >= self.max_steps and not terminated
        reward = self._reward(new_events)
        if truncated:
            self.world.done = True

        return (
            self._observation(),
            reward,
            terminated,
            truncated,
            self._info(terminated=terminated, truncated=truncated),
        )

    def render(self, mode: str = "human"):
        """Render the current environment state."""
        if mode == "ansi":
            return self.world.render_ascii()
        if mode == "rgb_array":
            return make_observation(self.world, self.scene_spec, "rgb", obs_radius=self.obs_radius)
        if mode == "human":
            session = play_scene(
                self.world.spec,
                prompt=self.world.spec.name,
                headless=False,
                max_frames=None,
            )
            return session
        msg = f"unsupported render mode: {mode}"
        raise ValueError(msg)

    def close(self):
        """Close the environment."""
        return None

    @property
    def goal(self) -> dict[str, object]:
        """Return the current goal as a serializable payload."""
        return self.scene_spec.goal.model_dump()

    def _observation(self):
        return make_observation(
            self.world,
            self.scene_spec,
            self.obs_mode,
            obs_radius=self.obs_radius,
        )

    def _reward(self, events: list[str]):
        return compute_reward(
            self.reward_mode,
            world=self.world,
            goal=self.scene_spec.goal,
            events=events,
        )

    def _info(self, *, terminated: bool, truncated: bool) -> dict[str, object]:
        verification = verify(self.world, self.scene_spec.goal)
        return {
            "events": list(self.world.event_log),
            "inventory": list(self.world.inventory),
            "agent_position": self.world.agent_position,
            "success": self.world.success,
            "step_count": self.world.step_count,
            "terminated": terminated,
            "truncated": truncated,
            "verifier": verification.model_dump(),
        }

    def _normalize_action(self, action):
        return to_world_action(action)

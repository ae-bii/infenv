"""Standard policy-attachable environment wrapper."""

from __future__ import annotations

from pathlib import Path

from infenv.generator import write_scene_artifacts
from infenv.renderer import play_scene
from infenv.schema import SceneSpec
from infenv.verifier import verify
from infenv.world import Action, World


class InfEnv:
    """Gymnasium-style wrapper around the gridworld runtime."""

    def __init__(
        self,
        scene_spec: SceneSpec,
        obs_mode: str = "symbolic",
        reward_mode: str = "sparse",
        max_steps: int = 500,
    ):
        self.scene_spec = SceneSpec.model_validate(scene_spec.model_dump())
        self.obs_mode = obs_mode
        self.reward_mode = reward_mode
        self.max_steps = max_steps
        self.world = World(self.scene_spec)

    def reset(self, seed: int | None = None):
        """Reset the wrapped world and return the initial observation and info."""
        if seed is not None:
            self.scene_spec = self.scene_spec.model_copy(update={"seed": seed})
        self.world = World(self.scene_spec)
        return self._observation(), self._info(terminated=False, truncated=False)

    def step(self, action):
        """Advance one step and return Gymnasium-style transition data."""
        normalized_action = self._normalize_action(action)
        self.world.step(normalized_action)

        terminated = self.world.success
        truncated = self.world.step_count >= self.max_steps and not terminated
        reward = self._reward(terminated)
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
            output_dir = Path("outputs/latest")
            _, preview_path = write_scene_artifacts(self.world.spec, output_dir)
            return str(preview_path)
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

    def _observation(self):
        observation = self.world.observe()
        if self.obs_mode == "symbolic":
            return observation.symbolic
        if self.obs_mode == "grid":
            return observation.grid
        if self.obs_mode == "multimodal":
            return {
                "goal_text": f"{self.scene_spec.goal.type}:{self.scene_spec.goal.target}",
                "symbolic": observation.symbolic,
                "grid": observation.grid,
            }
        msg = f"unsupported observation mode: {self.obs_mode}"
        raise ValueError(msg)

    def _reward(self, terminated: bool) -> float:
        if self.reward_mode == "sparse":
            return 1.0 if terminated else 0.0
        if self.reward_mode == "dense":
            return 1.0 if terminated else -0.01
        msg = f"unsupported reward mode: {self.reward_mode}"
        raise ValueError(msg)

    def _info(self, *, terminated: bool, truncated: bool) -> dict[str, object]:
        verification = verify(self.world, self.scene_spec.goal)
        return {
            "events": list(self.world.event_log),
            "inventory": list(self.world.inventory),
            "success": self.world.success,
            "step_count": self.world.step_count,
            "terminated": terminated,
            "truncated": truncated,
            "verifier": verification.model_dump(),
        }

    def _normalize_action(self, action) -> Action:
        if isinstance(action, Action):
            return action
        if isinstance(action, str):
            return Action(action.lower())
        msg = f"unsupported action type: {type(action)!r}"
        raise TypeError(msg)

"""Standard policy-attachable environment wrapper."""

from __future__ import annotations

from infenv.actions import to_world_action
from infenv.observations import make_observation
from infenv.renderer import HumanViewer
from infenv.rewards import compute_reward
from infenv.schema import SceneSpec
from infenv.verifier import VerificationResult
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
        self._viewer: HumanViewer | None = None
        verification = verify(self.world, self.scene_spec.active_goal)
        self._event_index = len(self.world.event_log)
        self._verifier_event_index = len(verification.events)

    def reset(self, seed: int | None = None):
        """Reset the wrapped world and return the initial observation and info."""
        if seed is not None:
            self.scene_spec = self.scene_spec.model_copy(update={"seed": seed})
        self.world = World(self.scene_spec)
        if self._viewer is not None:
            self._viewer.set_world(self.world)
        verification = verify(self.world, self.scene_spec.active_goal)
        self._event_index = len(self.world.event_log)
        self._verifier_event_index = len(verification.events)
        return (
            self._observation(),
            self._build_info(
                terminated=False,
                truncated=False,
                new_events=[],
                new_verifier_events=[],
                verification=verification,
            ),
        )

    def step(self, action):
        """Advance one step and return Gymnasium-style transition data."""
        normalized_action = self._normalize_action(action)
        self.world.step(normalized_action)
        new_events = self.world.event_log[self._event_index :]
        self._event_index = len(self.world.event_log)
        verification = verify(self.world, self.scene_spec.active_goal)
        new_verifier_events = verification.events[self._verifier_event_index :]
        self._verifier_event_index = len(verification.events)

        terminated = self.world.success or self.world.failed
        truncated = self.world.step_count >= self.max_steps and not terminated
        reward = self._reward(new_events)
        if truncated:
            self.world.done = True

        return (
            self._observation(),
            reward,
            terminated,
            truncated,
            self._build_info(
                terminated=terminated,
                truncated=truncated,
                new_events=new_events,
                new_verifier_events=new_verifier_events,
                verification=verification,
            ),
        )

    def render(self, mode: str = "human"):
        """Render the current environment state."""
        if mode == "ansi":
            return self.world.render_ascii()
        if mode == "rgb_array":
            return make_observation(self.world, self.scene_spec, "rgb", obs_radius=self.obs_radius)
        if mode == "human":
            if self._viewer is None or getattr(self._viewer, "_closed", False):
                self._viewer = HumanViewer(world=self.world, prompt=self.scene_spec.name)
            else:
                self._viewer.set_world(self.world)
            self._viewer.render()
            return self._viewer
        msg = f"unsupported render mode: {mode}"
        raise ValueError(msg)

    def close(self):
        """Close the environment."""
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        return None

    @property
    def goal(self) -> dict[str, object]:
        """Return the current goal as a serializable payload."""
        return (
            self.scene_spec.active_goal.model_dump()
            if self.scene_spec.active_goal is not None
            else {}
        )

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
            goal=self.scene_spec.active_goal,
            events=events,
        )

    def _build_info(
        self,
        *,
        terminated: bool,
        truncated: bool,
        new_events: list[str],
        new_verifier_events: list[str],
        verification: VerificationResult,
    ) -> dict[str, object]:
        return {
            "events": list(self.world.event_log),
            "new_events": new_events,
            "verifier_events": list(verification.events),
            "new_verifier_events": new_verifier_events,
            "inventory": list(self.world.inventory),
            "agent_position": self.world.agent_position,
            "success": self.world.success,
            "failed": self.world.failed,
            "failure_reason": self.world.failure_reason,
            "step_count": self.world.step_count,
            "terminated": terminated,
            "truncated": truncated,
            "verifier": verification.model_dump(),
        }

    def _normalize_action(self, action):
        return to_world_action(action)

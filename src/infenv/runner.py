"""Policy execution loop for InfEnv runtimes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from typing import TypedDict

import numpy as np
import pygame

from infenv.actions import to_world_action


class TraceEntry(TypedDict):
    """Single policy/environment step."""

    step: int
    action: str
    reward: float | dict[str, int]
    events: list[str]
    new_events: list[str]
    verifier_events: list[str]
    new_verifier_events: list[str]
    success: bool
    agent_position: tuple[int, int] | None
    inventory: list[str]
    failure_reason: str | None
    terminated: bool
    truncated: bool


class PolicyRunResult(TypedDict):
    """Result payload returned by the policy runner."""

    success: bool
    steps: int
    trace: list[TraceEntry]
    final_info: dict[str, Any]


class PolicyRunner:
    """Run a policy against an environment and collect a trace."""

    def __init__(
        self,
        env,
        policy,
        max_steps: int = 500,
        save_frames: bool = False,
        save_dir: str | Path | None = None,
    ):
        self.env = env
        self.policy = policy
        self.max_steps = max_steps
        self.save_frames = save_frames
        self.save_dir = Path(save_dir) if save_dir is not None else None
        self.frames_dir = self.save_dir / "frames" if self.save_dir is not None else None

        if self.save_dir is not None:
            self.save_dir.mkdir(parents=True, exist_ok=True)
        if self.frames_dir is not None:
            self.frames_dir.mkdir(parents=True, exist_ok=True)

    def run(self) -> PolicyRunResult:
        reset_result = self.env.reset()
        if isinstance(reset_result, tuple) and len(reset_result) == 2:
            obs, reset_info = reset_result
        else:
            obs = reset_result
            reset_info = {}

        task = {
            "goal": self.env.goal,
            "scene": self.env.scene_spec,
        }
        self.policy.reset(task)

        trace: list[TraceEntry] = []
        info: dict[str, object] = dict(reset_info)
        terminated = False
        truncated = False

        for step_idx in range(self.max_steps):
            action = self.policy.act(obs)
            obs, reward, terminated, truncated, info = self.env.step(action)
            trace.append(
                {
                    "step": step_idx,
                    "action": serialize_action(action),
                    "reward": reward,
                    "events": list(info.get("events", [])),
                    "new_events": list(info.get("new_events", [])),
                    "verifier_events": list(info.get("verifier_events", [])),
                    "new_verifier_events": list(info.get("new_verifier_events", [])),
                    "success": bool(info.get("success", False)),
                    "agent_position": info.get("agent_position"),
                    "inventory": list(info.get("inventory", [])),
                    "failure_reason": info.get("failure_reason"),
                    "terminated": terminated,
                    "truncated": truncated,
                }
            )

            if self.save_frames and self.frames_dir is not None:
                self._save_frame(step_idx)

            if terminated or truncated:
                break

        result: PolicyRunResult = {
            "success": trace[-1]["success"] if trace else bool(reset_info.get("success", False)),
            "steps": len(trace),
            "trace": trace,
            "final_info": info,
        }

        if self.save_dir is not None:
            trace_path = self.save_dir / "trace.json"
            trace_path.write_text(
                json.dumps(result, indent=2, default=str) + "\n",
                encoding="utf-8",
            )

        return result

    def _save_frame(self, step_idx: int) -> None:
        if self.frames_dir is None:
            return

        frame = np.asarray(self.env.render("rgb_array"))
        if not pygame.get_init():
            pygame.init()
        surface = pygame.surfarray.make_surface(np.transpose(frame, (1, 0, 2)))
        pygame.image.save(surface, self.frames_dir / f"{step_idx:04d}.png")


def serialize_action(action) -> str:
    """Convert a policy action to the canonical runtime action string."""
    return to_world_action(action).value

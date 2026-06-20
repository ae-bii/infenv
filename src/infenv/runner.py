"""Policy execution loop for the MiniGrid harness."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from infenv.actions import action_name
from infenv.artifacts import ensure_dir, save_frame, write_json, write_summary
from infenv.llm import StructuredOutputError
from infenv.llm import write_structured_output_artifacts
from infenv.observation_text import make_text_observation
from infenv.progress import status
from infenv.progress import spinner
from infenv.progress import track


class PolicyRunner:
    """Run a policy against an environment and collect a trace."""

    def __init__(
        self,
        env,
        policy,
        *,
        max_steps: int = 200,
        save_dir: Path | None = None,
        save_frames: bool = True,
        show_progress: bool = True,
    ):
        self.env = env
        self.policy = policy
        self.max_steps = max_steps
        self.save_dir = save_dir
        self.save_frames = save_frames
        self.show_progress = show_progress

    def run(self) -> dict[str, Any]:
        if self.save_dir is not None:
            ensure_dir(self.save_dir)

        obs, info = self.env.reset()
        self.policy.reset(
            {
                "info": info,
                "mission": info.get("mission"),
                "env_id": info.get("env_id"),
                "template": info.get("template"),
                "task": info.get("task"),
            }
        )

        trace: list[dict[str, Any]] = []
        total_reward = 0.0
        terminated = False
        truncated = False
        preview_saved = False
        last_action: str | None = None
        last_reward: float | None = None
        failure_error: StructuredOutputError | None = None

        if self.save_dir is not None:
            frame = self.env.render()
            if frame is not None:
                save_frame(self.save_dir / "preview.png", frame)
                preview_saved = True

        try:
            for step in track(
                range(self.max_steps),
                total=self.max_steps,
                desc="navigating",
                disable=not self.show_progress,
            ):
                observation_text = make_text_observation(
                    obs,
                    info,
                    last_action=last_action,
                    last_reward=last_reward,
                    step=step,
                )

                if self.show_progress and hasattr(self.policy, "llm"):
                    with spinner("waiting for navigator response", disable=not self.show_progress):
                        action = self.policy.act(obs, info=info)
                else:
                    action = self.policy.act(obs, info=info)
                obs, reward, terminated, truncated, info = self.env.step(action)
                total_reward += float(reward)

                frame_path = None
                if self.save_dir is not None and self.save_frames:
                    frame = self.env.render()
                    if frame is not None:
                        frame_path = self.save_dir / "frames" / f"{step:06d}.png"
                        save_frame(frame_path, frame)

                trace.append(
                    {
                        "step": step,
                        "observation_text": observation_text,
                        "action": action_name(action),
                        "llm_reason": getattr(self.policy, "last_reason", None),
                        "reward": float(reward),
                        "terminated": bool(terminated),
                        "truncated": bool(truncated),
                        "success": bool(info.get("success", False))
                        or (bool(terminated) and not bool(truncated) and float(reward) > 0.0),
                        "agent_position": info.get("agent_position"),
                        "inventory": list(info.get("inventory", [])),
                        "info": _json_safe_info(info),
                        "frame_path": str(frame_path) if frame_path is not None else None,
                    }
                )

                last_action = action_name(action)
                last_reward = float(reward)

                if terminated or truncated or last_action == "done":
                    break
        except StructuredOutputError as exc:
            failure_error = exc
            status(
                f"navigation failed after retries: {exc}",
                disable=not self.show_progress,
            )

        final_info = _json_safe_info(info)
        result = {
            "steps": len(trace),
            "total_reward": total_reward,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "trace": trace,
            "preview_saved": preview_saved,
            "final_info": final_info,
            "success": bool(trace[-1]["success"]) if trace else False,
            "policy_name": type(self.policy).__name__,
            "env_id": final_info.get("env_id"),
            "template": final_info.get("template"),
            "mission": final_info.get("mission"),
        }

        if failure_error is not None:
            result.update(
                {
                    "success": False,
                    "error": str(failure_error),
                    "failed_component": failure_error.component,
                    "failed_model": failure_error.model,
                    "failed_client": failure_error.client_label,
                }
            )

        if self.save_dir is not None:
            write_json(self.save_dir / "trace.json", trace)
            write_json(self.save_dir / "run_result.json", result)
            write_summary(
                self.save_dir / "summary.md",
                title="InfEnv Agent Run",
                fields={
                    "mission": final_info.get("mission"),
                    "env_id": final_info.get("env_id"),
                    "template": final_info.get("template"),
                    "steps": len(trace),
                    "total_reward": total_reward,
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                    "status": "failed" if failure_error is not None else "completed",
                    "error": str(failure_error) if failure_error is not None else "",
                },
            )
            if failure_error is not None:
                write_structured_output_artifacts(
                    self.save_dir,
                    prefix="navigator",
                    error=failure_error,
                )

        if failure_error is not None:
            raise failure_error
        return result


def _json_safe_info(info: dict[str, Any]) -> dict[str, Any]:
    safe: dict[str, Any] = {}
    for key, value in info.items():
        try:
            json.dumps(value)
            safe[key] = value
        except Exception:
            safe[key] = str(value)
    return safe

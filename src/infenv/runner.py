"""Policy execution loop for the MiniGrid harness."""

from __future__ import annotations

import json
from pathlib import Path
from threading import Event
from typing import Any
from typing import Callable

from infenv.actions import action_name
from infenv.artifacts import (
    ensure_dir,
    save_frame,
    save_gif,
    save_mp4,
    write_json,
    write_list_markdown,
    write_summary,
)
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
        event_callback: Callable[[dict[str, Any]], None] | None = None,
        cancel_event: Event | None = None,
        frame_callback: Callable[[Any, dict[str, Any]], None] | None = None,
    ):
        self.env = env
        self.policy = policy
        self.max_steps = max_steps
        self.save_dir = save_dir
        self.save_frames = save_frames
        self.show_progress = show_progress
        self.event_callback = event_callback
        self.cancel_event = cancel_event
        self.frame_callback = frame_callback

    def run(self) -> dict[str, Any]:
        if self.save_dir is not None:
            ensure_dir(self.save_dir)

        try:
            return self._run_impl()
        finally:
            self._close_policy()

    def _run_impl(self) -> dict[str, Any]:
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
        self._emit_event(
            {
                "type": "run_started",
                "mission": info.get("mission"),
                "env_id": info.get("env_id"),
                "template": info.get("template"),
            }
        )

        trace: list[dict[str, Any]] = []
        total_reward = 0.0
        terminated = False
        truncated = False
        preview_saved = False
        preview_path: Path | None = None
        last_action: str | None = None
        last_reward: float | None = None
        failure_error: StructuredOutputError | None = None
        cancelled = False
        saved_frame_paths: list[Path] = []

        if self.save_dir is not None:
            frame = self.env.render()
            if frame is not None:
                preview_path = self.save_dir / "preview.png"
                save_frame(preview_path, frame)
                preview_saved = True
                self._emit_frame(frame, info)
        elif self.frame_callback is not None:
            frame = self.env.render()
            if frame is not None:
                self._emit_frame(frame, info)

        try:
            for step in track(
                range(self.max_steps),
                total=self.max_steps,
                desc="navigating",
                disable=not self.show_progress,
            ):
                if self._is_cancelled():
                    cancelled = True
                    break
                policy_info = self._policy_info(info)
                observation_text = make_text_observation(
                    obs,
                    policy_info,
                    last_action=last_action,
                    last_reward=last_reward,
                    step=step,
                )

                needs_remote_call = False
                if hasattr(self.policy, "needs_remote_call"):
                    needs_remote_call = bool(self.policy.needs_remote_call(policy_info))
                self._emit_event(
                    {
                        "type": "step_started",
                        "step": step,
                        "agent_position": policy_info.get("agent_position"),
                        "inventory": list(policy_info.get("inventory", [])),
                        "observation_text": observation_text,
                    }
                )

                if self.show_progress and needs_remote_call:
                    self._emit_event(
                        {
                            "type": "remote_call_started",
                            "step": step,
                            "component": "navigator",
                        }
                    )
                    with spinner(
                        f"waiting for navigator response ({step + 1}/{self.max_steps})",
                        disable=not self.show_progress,
                    ):
                        action = self.policy.act(obs, info=policy_info)
                else:
                    action = self.policy.act(obs, info=policy_info)

                if self._is_cancelled():
                    cancelled = True
                    break

                obs, reward, terminated, truncated, info = self.env.step(action)
                total_reward += float(reward)

                frame_path = None
                if self.save_dir is not None and self.save_frames:
                    frame = self.env.render()
                    if frame is not None:
                        frame_path = self.save_dir / "frames" / f"{step:06d}.png"
                        save_frame(frame_path, frame)
                        saved_frame_paths.append(frame_path)
                        self._emit_frame(frame, info)
                elif self.frame_callback is not None:
                    frame = self.env.render()
                    if frame is not None:
                        self._emit_frame(frame, info)

                trace.append(
                    step_record := {
                        "step": step,
                        "observation_text": observation_text,
                        "action": action_name(action),
                        "llm_reason": getattr(self.policy, "last_reason", None),
                        "llm_intent": getattr(self.policy, "last_intent", None),
                        "controller_action": _controller_action_payload(self.policy),
                        "translated_action": getattr(self.policy, "last_translated_action", None),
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
                self._emit_event(
                    {
                        "type": "step_finished",
                        "step": step,
                        "action": step_record["action"],
                        "reward": float(reward),
                        "terminated": bool(terminated),
                        "truncated": bool(truncated),
                        "agent_position": info.get("agent_position"),
                        "llm_reason": getattr(self.policy, "last_reason", None),
                        "llm_intent": getattr(self.policy, "last_intent", None),
                        "controller_action": _controller_action_payload(self.policy),
                        "translated_action": getattr(self.policy, "last_translated_action", None),
                    }
                )

                last_action = action_name(action)
                last_reward = float(reward)
                if hasattr(self.policy, "observe_transition"):
                    self.policy.observe_transition(action=last_action, reward=last_reward)

                if terminated or truncated or last_action == "done":
                    break
        except StructuredOutputError as exc:
            failure_error = exc
            status(f"navigation failed: {exc}", disable=not self.show_progress)
            self._emit_event(
                {
                    "type": "run_failed",
                    "error": str(exc),
                    "component": exc.component,
                    "model": exc.model,
                }
            )

        final_info = _json_safe_info(info)
        if cancelled:
            self._emit_event(
                {
                    "type": "run_cancelled",
                    "steps": len(trace),
                    "total_reward": total_reward,
                }
            )
        result = {
            "steps": len(trace),
            "total_reward": total_reward,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "cancelled": bool(cancelled),
            "trace": trace,
            "preview_saved": preview_saved,
            "final_info": final_info,
            "success": (bool(trace[-1]["success"]) if trace else False) and not cancelled,
            "policy_name": type(self.policy).__name__,
            "env_id": final_info.get("env_id"),
            "template": final_info.get("template"),
            "mission": final_info.get("mission"),
        }
        animation_paths = _write_animation_artifacts(
            self.save_dir,
            preview_path=preview_path,
            frame_paths=saved_frame_paths,
        )
        if animation_paths:
            result.update(animation_paths)
        macro_trace = _policy_macro_trace(self.policy)
        if macro_trace:
            result["navigator_plan"] = macro_trace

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
            if macro_trace:
                write_json(self.save_dir / "navigator_plan.json", macro_trace)
                write_list_markdown(
                    self.save_dir / "navigator_plan.md",
                    title="InfEnv Navigator Plan",
                    lines=_navigator_plan_markdown_lines(macro_trace),
                )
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
                    "status": (
                        "failed"
                        if failure_error is not None
                        else "cancelled"
                        if cancelled
                        else "completed"
                    ),
                    "animation_gif": result.get("animation_gif", ""),
                    "animation_mp4": result.get("animation_mp4", ""),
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
        self._emit_event(
            {
                "type": "run_finished",
                "steps": len(trace),
                "total_reward": total_reward,
                "success": result["success"],
                "cancelled": bool(cancelled),
            }
        )
        return result

    def _emit_event(self, event: dict[str, Any]) -> None:
        if self.event_callback is None:
            return
        self.event_callback(event)

    def _emit_frame(self, frame: Any, info: dict[str, Any]) -> None:
        if self.frame_callback is None:
            return
        self.frame_callback(frame, info)

    def _close_policy(self) -> None:
        close = getattr(self.policy, "close", None)
        if not callable(close):
            return
        try:
            close()
        except Exception:
            pass

    def _is_cancelled(self) -> bool:
        return bool(self.cancel_event is not None and self.cancel_event.is_set())

    def _policy_info(self, info: dict[str, Any]) -> dict[str, Any]:
        policy_info = dict(info)
        if getattr(self.policy, "requires_pixels", False):
            frame = self.env.render()
            if frame is not None:
                policy_info["rendered_frame"] = frame
        return policy_info


def _json_safe_info(info: dict[str, Any]) -> dict[str, Any]:
    safe: dict[str, Any] = {}
    for key, value in info.items():
        try:
            json.dumps(value)
            safe[key] = value
        except Exception:
            safe[key] = str(value)
    return safe


def _controller_action_payload(policy: Any) -> dict[str, Any] | None:
    controller_action = getattr(policy, "last_controller_action", None)
    if controller_action is None:
        return None
    model_dump = getattr(controller_action, "model_dump", None)
    if callable(model_dump):
        try:
            return model_dump(mode="json")
        except TypeError:
            return model_dump()
    if isinstance(controller_action, dict):
        return controller_action
    return {"value": str(controller_action)}


def _policy_macro_trace(policy) -> list[dict[str, Any]]:
    export_plan_trace = getattr(policy, "export_plan_trace", None)
    if callable(export_plan_trace):
        trace = export_plan_trace()
        if isinstance(trace, list):
            return trace
    return []


def _write_animation_artifacts(
    save_dir: Path | None,
    *,
    preview_path: Path | None,
    frame_paths: list[Path],
) -> dict[str, str]:
    if save_dir is None:
        return {}

    ordered_paths: list[Path] = []
    if preview_path is not None and preview_path.exists():
        ordered_paths.append(preview_path)
    ordered_paths.extend(frame_paths)
    if not ordered_paths:
        return {}

    artifacts: dict[str, str] = {}
    gif_path = save_dir / "run.gif"
    if save_gif(gif_path, ordered_paths):
        artifacts["animation_gif"] = str(gif_path)

    mp4_path = save_dir / "run.mp4"
    if save_mp4(mp4_path, ordered_paths):
        artifacts["animation_mp4"] = str(mp4_path)

    return artifacts


def _navigator_plan_markdown_lines(macro_trace: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for index, item in enumerate(macro_trace, start=1):
        action = item.get("action")
        planned = ", ".join(item.get("planned_actions", [])) or "none"
        if action:
            intent = item.get("intent")
            lines.append(
                f"- **decision_{index}**: step={item.get('step_count')} "
                f"source={item.get('source')} action={action} "
                f"target={item.get('target') or 'none'}"
            )
            if intent:
                lines.append(f"  intent: {intent}")
        else:
            lines.append(
                f"- **decision_{index}**: step={item.get('step_count')} "
                f"source={item.get('source')} mode={item.get('mode')} "
                f"target={item.get('target') or 'none'} actions=[{planned}]"
            )
        prompt_tier = item.get("prompt_tier")
        if prompt_tier is not None:
            prompt_chars = item.get("prompt_chars")
            prompt_tokens = item.get("prompt_tokens")
            lines.append(
                f"  prompt: tier={prompt_tier} "
                f"chars={prompt_chars or 0} tokens~{prompt_tokens or 0}"
            )
        lines.append(f"  reason: {item.get('reason')}")
    return lines

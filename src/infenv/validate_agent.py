"""Validation helpers for the InfEnv harness."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from infenv.actions import VALID_ACTION_NAMES
from infenv.agent_loop import AgentHarness
from infenv.artifacts import write_json
from infenv.compiler import compile_task
from infenv.llm import make_llm_client
from infenv.planner import make_planner
from infenv.progress import track
from infenv.runtime import MiniGridRuntime
from infenv.specs import AgentRunConfig, TaskSpec


class ValidationCheck(BaseModel):
    """One validation check."""

    name: str
    passed: bool
    message: str


class ValidationReport(BaseModel):
    """Aggregate validation result."""

    valid: bool
    checks: list[ValidationCheck] = Field(default_factory=list)


def validate_agent_run(
    *,
    prompt: str,
    save_dir: Path,
    llm_provider: Literal["openai", "mock"] = "mock",
    max_steps: int = 10,
    show_progress: bool = False,
) -> ValidationReport:
    """Validate the full harness and its output artifacts."""

    save_dir.mkdir(parents=True, exist_ok=True)
    checks: list[ValidationCheck] = []

    config = AgentRunConfig(
        prompt=prompt,
        llm_provider=llm_provider,
        max_steps=max_steps,
        show_progress=show_progress,
        save_frames=True,
    )

    planner_llm = make_llm_client(llm_provider, config.planner_model, role="planner")
    planner = make_planner(llm_provider, planner_llm)
    task = None
    resolved = None
    env = None
    obs = None
    info: dict[str, object] | None = None
    harness_result: dict[str, object] | None = None

    for step_name in track(
        [
            "prompt_planned",
            "task_schema_valid",
            "compiled_to_env",
            "env_reset",
            "env_step",
            "env_render",
            "navigator_action_valid",
            "trace_saved",
            "summary_saved",
        ],
        total=9,
        desc="validate-agent",
        disable=not show_progress,
    ):
        if step_name == "prompt_planned":
            try:
                task = planner.plan(prompt, seed=config.seed)
                _append_check(
                    checks,
                    step_name,
                    True,
                    f"planned template={task.template}",
                )
            except Exception as exc:
                _append_check(checks, step_name, False, str(exc))
            continue

        if step_name == "task_schema_valid":
            if task is None:
                _append_check(checks, step_name, False, "skipped because planning failed")
            else:
                try:
                    task_model = TaskSpec.model_validate(task.model_dump())
                    _append_check(
                        checks,
                        step_name,
                        True,
                        f"validated template={task_model.template}",
                    )
                except Exception as exc:
                    _append_check(checks, step_name, False, str(exc))
            continue

        if step_name == "compiled_to_env":
            if task is None:
                _append_check(checks, step_name, False, "skipped because planning failed")
            else:
                try:
                    resolved = compile_task(task)
                    _append_check(
                        checks,
                        step_name,
                        resolved.env_id is not None,
                        f"env_id={resolved.env_id}",
                    )
                except Exception as exc:
                    _append_check(checks, step_name, False, str(exc))
            continue

        if step_name == "env_reset":
            if resolved is None:
                _append_check(checks, step_name, False, "skipped because compilation failed")
            else:
                try:
                    env = MiniGridRuntime(resolved, obs_mode=config.obs_mode)
                    obs, raw_info = env.reset()
                    info = dict(raw_info)
                    _append_check(
                        checks,
                        step_name,
                        obs is not None and info.get("env_id") is not None,
                        "environment reset succeeded",
                    )
                except Exception as exc:
                    _append_check(checks, step_name, False, str(exc))
                    env = None
            continue

        if step_name == "env_step":
            if env is None or obs is None or info is None:
                _append_check(checks, step_name, False, "skipped because reset failed")
            else:
                try:
                    obs, reward, terminated, truncated, raw_info = env.step("forward")
                    info = dict(raw_info)
                    _append_check(
                        checks,
                        step_name,
                        info.get("env_id") is not None and isinstance(reward, float),
                        f"step reward={reward} terminated={terminated} truncated={truncated}",
                    )
                except Exception as exc:
                    _append_check(checks, step_name, False, str(exc))
            continue

        if step_name == "env_render":
            if env is None:
                _append_check(checks, step_name, False, "skipped because reset failed")
            else:
                try:
                    frame = env.render()
                    _append_check(checks, step_name, frame is not None, "render produced a frame")
                except Exception as exc:
                    _append_check(checks, step_name, False, str(exc))
            continue

        if step_name == "navigator_action_valid":
            if env is None or obs is None or info is None:
                _append_check(checks, step_name, False, "skipped because reset failed")
            else:
                try:
                    if llm_provider == "mock":
                        from infenv.policies.mock_navigator import MockNavigatorPolicy

                        policy = MockNavigatorPolicy()
                    else:
                        from infenv.policies.llm_navigator import LLMNavigatorPolicy

                        navigator_llm = make_llm_client(
                            llm_provider,
                            config.navigator_model,
                            role="navigator",
                        )
                        policy = LLMNavigatorPolicy(navigator_llm)
                    navigator_action = policy.act(obs, info=info)
                    passed = (
                        isinstance(navigator_action, str) and navigator_action in VALID_ACTION_NAMES
                    )
                    _append_check(
                        checks,
                        step_name,
                        passed,
                        f"action={navigator_action}",
                    )
                except Exception as exc:
                    _append_check(checks, step_name, False, str(exc))
            continue

        if step_name == "trace_saved":
            try:
                if env is not None:
                    env.close()
                    env = None
                harness_result = AgentHarness().run(config, save_dir=save_dir)
                trace_path = save_dir / "trace.json"
                _append_check(
                    checks,
                    step_name,
                    trace_path.exists() and bool(harness_result["run"]["trace"]),
                    str(trace_path),
                )
            except Exception as exc:
                _append_check(checks, step_name, False, str(exc))
            continue

        if step_name == "summary_saved":
            summary_path = save_dir / "summary.md"
            _append_check(
                checks,
                step_name,
                summary_path.exists(),
                str(summary_path),
            )

    if env is not None:
        try:
            env.close()
        except Exception:
            pass

    if harness_result is not None:
        write_json(save_dir / "validation_harness_result.json", harness_result)

    valid = all(check.passed for check in checks) and len(checks) == 9
    return ValidationReport(valid=valid, checks=checks)


def _append_check(checks: list[ValidationCheck], name: str, passed: bool, message: str) -> None:
    checks.append(ValidationCheck(name=name, passed=passed, message=message))

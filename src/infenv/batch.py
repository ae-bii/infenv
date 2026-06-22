"""Batch evaluation entry points."""

from __future__ import annotations

import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import as_completed
from datetime import datetime
from pathlib import Path
from statistics import fmean
from threading import Lock
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from infenv.actions import VALID_ACTION_NAMES
from infenv.agent_loop import AgentHarness
from infenv.artifacts import write_json, write_text
from infenv.compiler import compile_task
from infenv.llm import default_planner_model
from infenv.llm import make_llm_client
from infenv.planner import make_planner
from infenv.policy_factory import make_policy
from infenv.progress import status
from infenv.progress import track
from infenv.prompt_suite import PromptCase
from infenv.prompt_suite import load_prompt_cases
from infenv.prompt_suite import prompt_suite_path
from infenv.runtime import MiniGridRuntime
from infenv.runner import PolicyRunner
from infenv.specs import AgentRunConfig, ResolvedEnvSpec, TaskSpec

BatchPolicyName = Literal[
    "llm",
    "mock",
    "random",
    "pixel_stub",
    "vision_stub",
    "controller_stub",
]


class BatchRunResult(BaseModel):
    """Outcome for one prompt/seed pair."""

    model_config = ConfigDict(extra="forbid")

    name: str
    prompt: str
    seed: int
    policy: str
    parse_success: bool
    compile_success: bool
    env_reset_success: bool
    action_valid: bool
    terminated: bool
    truncated: bool
    success: bool
    steps: int
    total_reward: float
    artifact_success: bool
    env_id: str | None = None
    template: str | None = None
    failure_stage: str | None = None
    run_dir: str
    trace_path: str
    summary_path: str
    preview_path: str | None = None
    failure_reason: str | None = None


class BatchMetrics(BaseModel):
    """Aggregate metrics across the full batch run."""

    model_config = ConfigDict(extra="forbid")

    num_prompts: int
    num_runs: int
    parse_success_rate: float
    compile_success_rate: float
    env_reset_success_rate: float
    action_valid_rate: float
    terminated_rate: float
    truncated_rate: float
    avg_steps: float
    avg_reward: float
    artifact_success_rate: float
    failure_stages: dict[str, int] = Field(default_factory=dict)
    failure_reasons: dict[str, int] = Field(default_factory=dict)


class BatchResult(BaseModel):
    """Full batch output payload."""

    model_config = ConfigDict(extra="forbid")

    output_dir: str
    prompts_path: str
    seeds: list[int]
    policy_name: str
    llm_provider: str
    obs_mode: str
    jobs: int
    save_frames: bool
    metrics: BatchMetrics
    runs: list[BatchRunResult]


def run_batch(
    prompts_path: Path,
    seeds: list[int],
    *,
    save_dir: Path | None = None,
    policy_name: BatchPolicyName = "llm",
    obs_mode: Literal["text", "symbolic", "rgb", "multimodal"] = "text",
    max_steps: int = 200,
    llm_provider: Literal["openai", "mock"] = "openai",
    model: str | None = None,
    save_frames: bool = True,
    jobs: int = 1,
    no_progress: bool = False,
) -> BatchResult:
    """Run batch evaluation across prompt cases and seeds."""

    model = model or default_planner_model()
    if jobs < 1:
        raise ValueError("jobs must be at least 1")
    prompt_cases = load_prompt_cases(prompts_path)
    if policy_name not in {
        "llm",
        "mock",
        "random",
        "pixel_stub",
        "vision_stub",
        "controller_stub",
    }:
        raise ValueError("batch does not support interactive or replay policies")
    output_dir = _make_output_dir(save_dir)
    runs_dir = output_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    job_specs = [(prompt_case, seed) for prompt_case in prompt_cases for seed in seeds]
    worker_count = min(jobs, len(job_specs)) if job_specs else 1
    runs: list[BatchRunResult | None] = [None] * len(job_specs)
    child_no_progress = no_progress or worker_count > 1
    event_lock = Lock()
    if worker_count <= 1:
        for index, (prompt_case, seed) in enumerate(
            track(
                job_specs,
                total=len(job_specs),
                desc="batch",
                disable=no_progress,
            )
        ):
            runs[index] = _evaluate_run(
                prompt_case=prompt_case,
                seed=seed,
                runs_dir=runs_dir,
                policy_name=policy_name,
                obs_mode=obs_mode,
                max_steps=max_steps,
                llm_provider=llm_provider,
                model=model,
                save_frames=save_frames,
                no_progress=child_no_progress,
                event_callback=_make_batch_event_callback(
                    prompt_case.name,
                    seed,
                    max_steps=max_steps,
                    disable=no_progress,
                    lock=event_lock,
                )
                if worker_count > 1 and not no_progress
                else None,
            )
    else:
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            future_to_index = {
                executor.submit(
                    _evaluate_run,
                    prompt_case=prompt_case,
                    seed=seed,
                    runs_dir=runs_dir,
                    policy_name=policy_name,
                    obs_mode=obs_mode,
                    max_steps=max_steps,
                    llm_provider=llm_provider,
                    model=model,
                    save_frames=save_frames,
                    no_progress=child_no_progress,
                    event_callback=_make_batch_event_callback(
                        prompt_case.name,
                        seed,
                        max_steps=max_steps,
                        disable=no_progress,
                        lock=event_lock,
                    )
                    if not no_progress
                    else None,
                ): index
                for index, (prompt_case, seed) in enumerate(job_specs)
            }
            for future in track(
                as_completed(future_to_index),
                total=len(future_to_index),
                desc=f"batch ({worker_count} jobs)",
                disable=no_progress,
            ):
                index = future_to_index[future]
                run = future.result()
                runs[index] = run
                status(
                    _format_batch_run_status(index + 1, len(job_specs), run),
                    disable=no_progress,
                )

    finalized_runs = [run for run in runs if run is not None]
    metrics = _compute_metrics(prompt_cases, finalized_runs)
    result = BatchResult(
        output_dir=str(output_dir),
        prompts_path=str(prompts_path),
        seeds=seeds,
        policy_name=policy_name,
        llm_provider=llm_provider,
        obs_mode=obs_mode,
        jobs=worker_count,
        save_frames=save_frames,
        metrics=metrics,
        runs=finalized_runs,
    )

    write_json(output_dir / "results.json", result)
    write_text(output_dir / "summary.md", _summary_markdown(result))
    return result


def render_summary_table(result: BatchResult) -> str:
    """Render a compact text summary suitable for stdout."""

    rows = [
        ("num_prompts", str(result.metrics.num_prompts)),
        ("num_runs", str(result.metrics.num_runs)),
        ("parse_success_rate", f"{result.metrics.parse_success_rate:.2%}"),
        ("compile_success_rate", f"{result.metrics.compile_success_rate:.2%}"),
        ("env_reset_success_rate", f"{result.metrics.env_reset_success_rate:.2%}"),
        ("action_valid_rate", f"{result.metrics.action_valid_rate:.2%}"),
        ("terminated_rate", f"{result.metrics.terminated_rate:.2%}"),
        ("truncated_rate", f"{result.metrics.truncated_rate:.2%}"),
        ("avg_steps", f"{result.metrics.avg_steps:.2f}"),
        ("avg_reward", f"{result.metrics.avg_reward:.2f}"),
        ("artifact_success_rate", f"{result.metrics.artifact_success_rate:.2%}"),
        ("policy_name", result.policy_name),
        ("llm_provider", result.llm_provider),
        ("obs_mode", result.obs_mode),
        ("jobs", str(result.jobs)),
        ("save_frames", str(result.save_frames)),
        ("output_dir", result.output_dir),
    ]

    width = max(len(label) for label, _ in rows)
    lines = ["Batch summary", "-" * (width + 22)]
    for label, value in rows:
        lines.append(f"{label.ljust(width)} | {value}")

    if result.metrics.failure_reasons:
        lines.append("failure_reasons".ljust(width) + " |")
        for reason, count in sorted(result.metrics.failure_reasons.items()):
            lines.append(f"{'':{width}} | {reason}: {count}")
    if result.metrics.failure_stages:
        lines.append("failure_stages".ljust(width) + " |")
        for stage, count in sorted(result.metrics.failure_stages.items()):
            lines.append(f"{'':{width}} | {stage}: {count}")
    return "\n".join(lines)


def _make_output_dir(save_dir: Path | None) -> Path:
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        return save_dir
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path("outputs") / f"batch_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _evaluate_run(
    *,
    prompt_case: PromptCase,
    seed: int,
    runs_dir: Path,
    policy_name: str,
    obs_mode: Literal["text", "symbolic", "rgb", "multimodal"],
    max_steps: int,
    llm_provider: Literal["openai", "mock"],
    model: str,
    save_frames: bool,
    no_progress: bool,
    event_callback=None,
) -> BatchRunResult:
    run_name = f"{_slugify(prompt_case.name)}_seed_{seed}"
    run_dir = runs_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    if policy_name in {"llm", "mock"}:
        effective_provider: Literal["openai", "mock"] = (
            "mock" if policy_name == "mock" else llm_provider
        )
        config = AgentRunConfig(
            prompt=prompt_case.prompt,
            seed=seed,
            planner_model=model,
            navigator_model=model,
            llm_provider=effective_provider,
            max_steps=max_steps,
            obs_mode=obs_mode,
            save_frames=save_frames,
            show_progress=not no_progress,
        )
        try:
            result = AgentHarness().run(config, save_dir=run_dir, event_callback=event_callback)
            task = TaskSpec.model_validate(result["task"])
            resolved = ResolvedEnvSpec.model_validate(result["resolved"])
            run_result = result["run"]
            parse_success = True
            compile_success = True
            env_reset_success = True
        except Exception as exc:
            failure_stage = _detect_failure_stage(run_dir)
            failure_reason = str(exc)
            run_result = BatchRunResult(
                name=prompt_case.name,
                prompt=prompt_case.prompt,
                seed=seed,
                policy=policy_name,
                parse_success=False,
                compile_success=False,
                env_reset_success=False,
                action_valid=False,
                terminated=False,
                truncated=False,
                success=False,
                steps=0,
                total_reward=0.0,
                artifact_success=False,
                env_id=None,
                template=None,
                failure_stage=failure_stage,
                run_dir=str(run_dir),
                trace_path=str(run_dir / "trace.json"),
                summary_path=str(run_dir / "summary.md"),
                preview_path=str(run_dir / "preview.png"),
                failure_reason=failure_reason,
            )
            _write_case_artifacts(run_dir, run_result)
            return run_result
    else:
        try:
            planner_llm = make_llm_client(llm_provider, model, role="planner")
            planner = make_planner(llm_provider, planner_llm)
            task = planner.plan(prompt_case.prompt, seed=seed)
            parse_success = True
            resolved = compile_task(task)
            compile_success = True
            write_text(run_dir / "command.txt", prompt_case.prompt + "\n")
            write_json(run_dir / "task_spec.json", task)
            write_json(run_dir / "resolved_env_spec.json", resolved)
            env = MiniGridRuntime(resolved, obs_mode=obs_mode)
            env_reset_success = False
            try:
                policy = make_policy(
                    policy_name,
                    env=env,
                    llm_provider=llm_provider,
                    model=model,
                )
                runner = PolicyRunner(
                    env,
                    policy,
                    max_steps=max_steps,
                    save_dir=run_dir,
                    save_frames=save_frames,
                    show_progress=not no_progress,
                    event_callback=event_callback,
                )
                run_result = runner.run()
                env_reset_success = True
            finally:
                env.close()
        except Exception as exc:
            run_result = BatchRunResult(
                name=prompt_case.name,
                prompt=prompt_case.prompt,
                seed=seed,
                policy=policy_name,
                parse_success=False,
                compile_success=False,
                env_reset_success=False,
                action_valid=False,
                terminated=False,
                truncated=False,
                success=False,
                steps=0,
                total_reward=0.0,
                artifact_success=False,
                failure_stage=_detect_failure_stage(run_dir),
                run_dir=str(run_dir),
                trace_path=str(run_dir / "trace.json"),
                summary_path=str(run_dir / "summary.md"),
                preview_path=str(run_dir / "preview.png"),
                failure_reason=str(exc),
            )
            _write_case_artifacts(run_dir, run_result)
            return run_result

    trace = list(run_result["trace"])
    action_valid = all(entry["action"] in VALID_ACTION_NAMES for entry in trace)
    artifact_success = all(
        (run_dir / filename).exists()
        for filename in (
            "command.txt",
            "task_spec.json",
            "resolved_env_spec.json",
            "trace.json",
            "summary.md",
            "preview.png",
        )
    )

    preview_path = run_dir / "preview.png"
    failure_reason = run_result["final_info"].get("failure_reason")
    run_result = BatchRunResult(
        name=prompt_case.name,
        prompt=prompt_case.prompt,
        seed=seed,
        policy=policy_name,
        parse_success=parse_success,
        compile_success=compile_success,
        env_reset_success=env_reset_success,
        action_valid=action_valid,
        terminated=bool(run_result["terminated"]),
        truncated=bool(run_result["truncated"]),
        success=bool(run_result["success"]),
        steps=int(run_result["steps"]),
        total_reward=float(run_result["total_reward"]),
        artifact_success=artifact_success,
        env_id=run_result.get("env_id"),
        template=run_result.get("template"),
        failure_stage=(
            _detect_failure_stage(run_dir) if (failure_reason or run_result.get("error")) else None
        ),
        run_dir=str(run_dir),
        trace_path=str(run_dir / "trace.json"),
        summary_path=str(run_dir / "summary.md"),
        preview_path=str(preview_path) if preview_path.exists() else None,
        failure_reason=failure_reason,
    )
    _write_case_artifacts(run_dir, run_result)
    return run_result


def _compute_metrics(prompt_cases: list[PromptCase], runs: list[BatchRunResult]) -> BatchMetrics:
    failure_stages = Counter(
        run.failure_stage
        for run in runs
        if run.failure_stage is not None and run.failure_stage != ""
    )
    failure_reasons = Counter(
        run.failure_reason
        for run in runs
        if run.failure_reason is not None and run.failure_reason != ""
    )
    return BatchMetrics(
        num_prompts=len(prompt_cases),
        num_runs=len(runs),
        parse_success_rate=_rate(run.parse_success for run in runs),
        compile_success_rate=_rate(run.compile_success for run in runs),
        env_reset_success_rate=_rate(run.env_reset_success for run in runs),
        action_valid_rate=_rate(run.action_valid for run in runs),
        terminated_rate=_rate(run.terminated for run in runs),
        truncated_rate=_rate(run.truncated for run in runs),
        avg_steps=fmean([run.steps for run in runs]) if runs else 0.0,
        avg_reward=fmean([run.total_reward for run in runs]) if runs else 0.0,
        artifact_success_rate=_rate(run.artifact_success for run in runs),
        failure_stages=dict(sorted(failure_stages.items())),
        failure_reasons=dict(sorted(failure_reasons.items())),
    )


def _summary_markdown(result: BatchResult) -> str:
    lines = ["# Batch Summary", ""]
    lines.append(f"- prompts: {result.metrics.num_prompts}")
    lines.append(f"- runs: {result.metrics.num_runs}")
    lines.append(f"- parse_success_rate: {result.metrics.parse_success_rate:.2%}")
    lines.append(f"- compile_success_rate: {result.metrics.compile_success_rate:.2%}")
    lines.append(f"- env_reset_success_rate: {result.metrics.env_reset_success_rate:.2%}")
    lines.append(f"- action_valid_rate: {result.metrics.action_valid_rate:.2%}")
    lines.append(f"- terminated_rate: {result.metrics.terminated_rate:.2%}")
    lines.append(f"- truncated_rate: {result.metrics.truncated_rate:.2%}")
    lines.append(f"- avg_steps: {result.metrics.avg_steps:.2f}")
    lines.append(f"- avg_reward: {result.metrics.avg_reward:.2f}")
    lines.append(f"- artifact_success_rate: {result.metrics.artifact_success_rate:.2%}")
    if result.metrics.failure_stages:
        lines.append("")
        lines.append("## Failure Stages")
        for stage, count in sorted(result.metrics.failure_stages.items()):
            lines.append(f"- {stage}: {count}")
    if result.metrics.failure_reasons:
        lines.append("")
        lines.append("## Failure Reasons")
        for reason, count in sorted(result.metrics.failure_reasons.items()):
            lines.append(f"- {reason}: {count}")
    return "\n".join(lines) + "\n"


def _rate(values) -> float:
    values = list(values)
    if not values:
        return 0.0
    return sum(1 for value in values if value) / len(values)


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower())
    slug = slug.strip("_")
    return slug or "run"


def _detect_failure_stage(run_dir: Path) -> str:
    if (run_dir / "planner_error.json").exists():
        return "planner"
    if (run_dir / "navigator_error.json").exists():
        return "navigator"
    if (run_dir / "resolved_env_spec.json").exists() and not (run_dir / "trace.json").exists():
        return "compiler"
    return "unknown"


def _write_case_artifacts(run_dir: Path, result: BatchRunResult) -> None:
    write_json(run_dir / "case_result.json", result)
    lines = [
        f"# Case Summary",
        "",
        f"- name: {result.name}",
        f"- prompt: {result.prompt}",
        f"- seed: {result.seed}",
        f"- policy: {result.policy}",
        f"- success: {result.success}",
        f"- template: {result.template}",
        f"- env_id: {result.env_id}",
        f"- failure_stage: {result.failure_stage or ''}",
        f"- failure_reason: {result.failure_reason or ''}",
        f"- run_dir: {result.run_dir}",
        f"- trace_path: {result.trace_path}",
        f"- summary_path: {result.summary_path}",
        "",
    ]
    write_text(run_dir / "case_summary.md", "\n".join(lines))


def _format_batch_run_status(index: int, total: int, result: BatchRunResult) -> str:
    state = "ok" if result.success else "fail"
    template = result.template or "unknown"
    env_id = result.env_id or "unknown"
    reward = f"{result.total_reward:.2f}"
    return (
        f"[{index}/{total}] {result.name} seed={result.seed} "
        f"{state} template={template} env={env_id} steps={result.steps} reward={reward}"
    )


def _make_batch_event_callback(
    name: str,
    seed: int,
    *,
    max_steps: int,
    disable: bool,
    lock: Lock,
):
    label = f"{name} seed={seed}"
    last_step = -1

    def emit(message: str) -> None:
        with lock:
            status(f"[{label}] {message}", disable=disable)

    def callback(event: dict[str, object]) -> None:
        nonlocal last_step
        event_type = event.get("type")
        if event_type == "planner_started":
            emit("planning")
            return
        if event_type == "planner_finished":
            template = event.get("template") or "unknown"
            env_id = event.get("env_id") or "unknown"
            emit(f"planned template={template} env={env_id}")
            return
        if event_type == "planner_failed":
            emit(f"planner failed: {event.get('error')}")
            return
        if event_type == "navigator_started":
            env_id = event.get("env_id") or "unknown"
            emit(f"navigating env={env_id}")
            return
        if event_type == "step_finished":
            step_value = event.get("step", -1)
            reward_value = event.get("reward", 0.0)
            step = int(step_value) if isinstance(step_value, (int, float, str)) else -1
            terminated = bool(event.get("terminated"))
            truncated = bool(event.get("truncated"))
            if step != 0 and (step + 1) % 10 != 0 and not terminated and not truncated:
                return
            if step <= last_step and not terminated and not truncated:
                return
            last_step = step
            action = event.get("action") or "unknown"
            reward = (
                float(reward_value)
                if isinstance(reward_value, (int, float, str))
                else 0.0
            )
            emit(f"step {step + 1}/{max_steps} action={action} reward={reward:.2f}")
            return
        if event_type == "run_failed":
            emit(f"run failed: {event.get('error')}")
            return
        if event_type == "run_cancelled":
            emit("run cancelled")
            return
        if event_type == "run_finished":
            steps_value = event.get("steps", 0)
            reward_value = event.get("total_reward", 0.0)
            steps = int(steps_value) if isinstance(steps_value, (int, float, str)) else 0
            reward = (
                float(reward_value)
                if isinstance(reward_value, (int, float, str))
                else 0.0
            )
            success = bool(event.get("success"))
            emit(f"finished steps={steps} reward={reward:.2f} success={success}")

    return callback

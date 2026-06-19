"""Batch evaluation entry points."""

from __future__ import annotations

import json
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import fmean

import yaml
from pydantic import BaseModel, ConfigDict, Field

from infenv.agent import SolveResult, solve_scene
from infenv.env import InfEnv
from infenv.generator import generate_scene, write_scene_artifacts
from infenv.parser import parse_prompt
from infenv.policies import LLMPolicy, Policy, RandomPolicy, ScriptedPolicy, VisionPolicyStub
from infenv.runner import PolicyRunner
from infenv.runner import PolicyRunResult
from infenv.schema import SceneSpec
from infenv.validator import ValidationReport, validate_scene


class PromptCase(BaseModel):
    """One named prompt entry from the batch manifest."""

    model_config = ConfigDict(extra="forbid")

    name: str
    prompt: str


class WorldResult(BaseModel):
    """Outcome for one prompt/seed pair."""

    model_config = ConfigDict(extra="forbid")

    name: str
    prompt: str
    seed: int
    parse_success: bool
    generation_success: bool = False
    validation_success: bool
    solve_success: bool
    steps: int = 0
    failure_reason: str | None = None
    policy_name: str | None = None
    policy_success: bool | None = None
    policy_steps: int = 0
    policy_reward: float = 0.0
    policy_timeout: bool = False
    spec_path: str | None = None
    screenshot_path: str | None = None
    trace_path: str | None = None
    validator_report_path: str | None = None
    policy_trace_path: str | None = None
    validation: ValidationReport | None = None
    solve: SolveResult | None = None


class BatchMetrics(BaseModel):
    """Aggregate metrics across the full batch run."""

    model_config = ConfigDict(extra="forbid")

    num_prompts: int
    num_worlds: int
    parse_success_rate: float
    validation_success_rate: float
    solve_success_rate: float
    average_steps: float
    generation_success_rate: float = 0.0
    policy_success_rate: float = 0.0
    average_steps_to_success: float = 0.0
    average_reward: float = 0.0
    timeout_rate: float = 0.0
    failure_reasons: dict[str, int] = Field(default_factory=dict)


class BatchResult(BaseModel):
    """Full batch output payload."""

    model_config = ConfigDict(extra="forbid")

    output_dir: str
    prompts_path: str
    seeds: list[int]
    policy_name: str | None = None
    obs_mode: str = "symbolic"
    reward_mode: str = "sparse"
    save_frames: bool = False
    metrics: BatchMetrics
    worlds: list[WorldResult]


def run_batch(
    prompts_path: Path,
    seeds: list[int],
    *,
    save_dir: Path | None = None,
    policy_name: str | None = None,
    obs_mode: str = "symbolic",
    obs_radius: int = 5,
    reward_mode: str = "sparse",
    max_steps: int = 500,
    llm_provider: str = "mock",
    model: str = "gpt-5.5",
    save_frames: bool = False,
) -> BatchResult:
    """Run batch evaluation across prompt cases and seeds."""
    prompt_cases = _load_prompt_cases(prompts_path)
    output_dir = _make_output_dir(save_dir)
    scenes_dir = output_dir / "scenes"
    screenshots_dir = output_dir / "screenshots"
    specs_dir = output_dir / "specs"
    traces_dir = output_dir / "traces"
    frames_dir = output_dir / "frames"
    validator_reports_dir = output_dir / "validator_reports"
    for directory in (
        scenes_dir,
        screenshots_dir,
        specs_dir,
        traces_dir,
        frames_dir,
        validator_reports_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    worlds: list[WorldResult] = []
    for prompt_case in prompt_cases:
        for seed in seeds:
            worlds.append(
                _evaluate_world(
                    prompt_case=prompt_case,
                    seed=seed,
                    output_dir=output_dir,
                    scenes_dir=scenes_dir,
                    screenshots_dir=screenshots_dir,
                    specs_dir=specs_dir,
                    traces_dir=traces_dir,
                    frames_dir=frames_dir,
                    validator_reports_dir=validator_reports_dir,
                    policy_name=policy_name,
                    obs_mode=obs_mode,
                    obs_radius=obs_radius,
                    reward_mode=reward_mode,
                    max_steps=max_steps,
                    llm_provider=llm_provider,
                    model=model,
                    save_frames=save_frames,
                )
            )

    metrics = _compute_metrics(prompt_cases, worlds)
    result = BatchResult(
        output_dir=str(output_dir),
        prompts_path=str(prompts_path),
        seeds=seeds,
        policy_name=policy_name,
        obs_mode=obs_mode,
        reward_mode=reward_mode,
        save_frames=save_frames,
        metrics=metrics,
        worlds=worlds,
    )

    (output_dir / "results.json").write_text(
        result.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "summary.md").write_text(_summary_markdown(result), encoding="utf-8")
    return result


def render_summary_table(result: BatchResult) -> str:
    """Render a compact text summary suitable for stdout."""
    rows = [
        ("num_prompts", str(result.metrics.num_prompts)),
        ("num_worlds", str(result.metrics.num_worlds)),
        ("parse_success_rate", f"{result.metrics.parse_success_rate:.2%}"),
        ("generation_success_rate", f"{result.metrics.generation_success_rate:.2%}"),
        ("validation_success_rate", f"{result.metrics.validation_success_rate:.2%}"),
        ("solve_success_rate", f"{result.metrics.solve_success_rate:.2%}"),
        ("average_steps", f"{result.metrics.average_steps:.2f}"),
    ]
    if result.policy_name is not None:
        rows.extend(
            [
                ("policy_name", result.policy_name),
                ("obs_mode", result.obs_mode),
                ("reward_mode", result.reward_mode),
                ("save_frames", str(result.save_frames)),
                ("policy_success_rate", f"{result.metrics.policy_success_rate:.2%}"),
                ("average_steps_to_success", f"{result.metrics.average_steps_to_success:.2f}"),
                ("average_reward", f"{result.metrics.average_reward:.2f}"),
                ("timeout_rate", f"{result.metrics.timeout_rate:.2%}"),
            ]
        )
    rows.append(("output_dir", result.output_dir))

    width = max(len(label) for label, _ in rows)
    lines = ["Batch summary", "-" * (width + 22)]
    for label, value in rows:
        lines.append(f"{label.ljust(width)} | {value}")

    if result.metrics.failure_reasons:
        lines.append("failure_reasons".ljust(width) + " |")
        for reason, count in sorted(result.metrics.failure_reasons.items()):
            lines.append(f"{'':{width}} | {reason}: {count}")
    return "\n".join(lines)


def _load_prompt_cases(prompts_path: Path) -> list[PromptCase]:
    payload = yaml.safe_load(prompts_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        msg = f"expected a list of prompts in {prompts_path}"
        raise ValueError(msg)
    return [PromptCase.model_validate(item) for item in payload]


def _make_output_dir(save_dir: Path | None) -> Path:
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        return save_dir
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path("outputs") / f"batch_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _evaluate_world(
    *,
    prompt_case: PromptCase,
    seed: int,
    output_dir: Path,
    scenes_dir: Path,
    screenshots_dir: Path,
    specs_dir: Path,
    traces_dir: Path,
    frames_dir: Path,
    validator_reports_dir: Path,
    policy_name: str | None,
    obs_mode: str,
    obs_radius: int,
    reward_mode: str,
    max_steps: int,
    llm_provider: str,
    model: str,
    save_frames: bool,
) -> WorldResult:
    base_name = f"{prompt_case.name}_seed{seed}"
    trace_path = traces_dir / f"{base_name}.json"
    validator_report_path = validator_reports_dir / f"{base_name}.json"
    scene_path = scenes_dir / f"{base_name}.json"
    spec_copy_path = specs_dir / f"{base_name}.json"
    screenshot_path = screenshots_dir / f"{base_name}.png"
    policy_work_dir = output_dir / ".policy_runs" / base_name
    policy_trace_path = traces_dir / f"{base_name}_policy.json" if policy_name else None

    parse_success = False
    generation_success = False
    validation_success = False
    solve_success = False
    policy_success: bool | None = None
    policy_steps = 0
    policy_reward = 0.0
    policy_timeout = False
    failure_reason: str | None = None

    request = None
    scene = None
    validation = None
    solve = None
    policy_result: PolicyRunResult | None = None

    try:
        request = parse_prompt(prompt_case.prompt, seed=seed)
        parse_success = True
    except Exception as exc:
        failure_reason = f"parse_error: {exc}"
        _write_policy_trace(
            policy_trace_path,
            {
                "name": prompt_case.name,
                "prompt": prompt_case.prompt,
                "seed": seed,
                "policy_name": policy_name,
                "skipped": "parse_failed",
                "error": str(exc),
            },
        )
        _write_trace(
            trace_path,
            {
                "name": prompt_case.name,
                "prompt": prompt_case.prompt,
                "seed": seed,
                "parse_success": parse_success,
                "generation_success": generation_success,
                "error": str(exc),
            },
        )
        return WorldResult(
            name=prompt_case.name,
            prompt=prompt_case.prompt,
            seed=seed,
            parse_success=False,
            generation_success=False,
            validation_success=False,
            solve_success=False,
            failure_reason=failure_reason,
            policy_name=policy_name,
            policy_success=False if policy_name is not None else None,
            trace_path=str(trace_path),
            policy_trace_path=str(policy_trace_path) if policy_trace_path is not None else None,
        )

    try:
        scene = generate_scene(request)
        generation_success = True
        _store_scene_artifacts(
            scene,
            scene_path=scene_path,
            spec_copy_path=spec_copy_path,
            screenshot_path=screenshot_path,
            staging_dir=specs_dir / f".{base_name}",
        )
    except Exception as exc:
        failure_reason = f"generation_error: {exc}"
        _write_policy_trace(
            policy_trace_path,
            {
                "name": prompt_case.name,
                "prompt": prompt_case.prompt,
                "seed": seed,
                "policy_name": policy_name,
                "skipped": "generation_failed",
                "request": None if request is None else request.model_dump(),
                "error": str(exc),
            },
        )
        _write_trace(
            trace_path,
            {
                "name": prompt_case.name,
                "prompt": prompt_case.prompt,
                "seed": seed,
                "request": None if request is None else request.model_dump(),
                "parse_success": parse_success,
                "generation_success": generation_success,
                "error": str(exc),
            },
        )
        return WorldResult(
            name=prompt_case.name,
            prompt=prompt_case.prompt,
            seed=seed,
            parse_success=True,
            generation_success=False,
            validation_success=False,
            solve_success=False,
            failure_reason=failure_reason,
            policy_name=policy_name,
            policy_success=False if policy_name is not None else None,
            trace_path=str(trace_path),
            policy_trace_path=str(policy_trace_path) if policy_trace_path is not None else None,
        )

    try:
        validation = validate_scene(scene)
        validation_success = validation.valid
        _write_validator_report(validator_report_path, validation)
        solve = solve_scene(scene) if validation.valid else None
        if validation.valid and solve is not None:
            solve_success = solve.success
            if solve.success:
                solve_steps = solve.steps
            else:
                solve_steps = solve.steps
                if failure_reason is None:
                    failure_reason = solve.failure_reason or "solve_failed"
        else:
            solve_steps = 0
            if failure_reason is None:
                failure_reason = "validation_failed"
    except Exception as exc:
        failure_reason = f"validation_error: {exc}"
        _write_policy_trace(
            policy_trace_path,
            {
                "name": prompt_case.name,
                "prompt": prompt_case.prompt,
                "seed": seed,
                "policy_name": policy_name,
                "skipped": "validation_error",
                "request": None if request is None else request.model_dump(),
                "scene": None if scene is None else scene.model_dump(),
                "error": str(exc),
            },
        )
        _write_trace(
            trace_path,
            {
                "name": prompt_case.name,
                "prompt": prompt_case.prompt,
                "seed": seed,
                "request": None if request is None else request.model_dump(),
                "scene": None if scene is None else scene.model_dump(),
                "parse_success": parse_success,
                "generation_success": generation_success,
                "error": str(exc),
            },
        )
        return WorldResult(
            name=prompt_case.name,
            prompt=prompt_case.prompt,
            seed=seed,
            parse_success=True,
            generation_success=True,
            validation_success=False,
            solve_success=False,
            failure_reason=failure_reason,
            policy_name=policy_name,
            policy_success=False if policy_name is not None else None,
            spec_path=str(scene_path),
            screenshot_path=str(screenshot_path),
            trace_path=str(trace_path),
            validator_report_path=str(validator_report_path),
            policy_trace_path=str(policy_trace_path) if policy_trace_path is not None else None,
        )

    if policy_name is not None:
        policy = _make_policy(policy_name, seed=seed, llm_provider=llm_provider, model=model)
        if validation is not None and validation.valid:
            try:
                policy_result = _run_policy_episode(
                    scene,
                    policy,
                    obs_mode=obs_mode,
                    reward_mode=reward_mode,
                    obs_radius=obs_radius,
                    max_steps=max_steps,
                    save_frames=save_frames,
                    save_dir=policy_work_dir,
                )
                policy_success = bool(policy_result["success"])
                policy_steps = int(policy_result["steps"])
                final_trace = policy_result["trace"]
                final_reward = final_trace[-1]["reward"] if final_trace else 0.0
                policy_reward = _reward_scalar(final_reward)
                policy_timeout = bool(policy_result["final_info"].get("truncated", False))
                _finalize_policy_outputs(
                    work_dir=policy_work_dir,
                    policy_trace_path=policy_trace_path,
                    frames_dir=frames_dir,
                    base_name=base_name,
                    save_frames=save_frames,
                )
            except Exception as exc:
                policy_success = False
                failure_reason = failure_reason or f"policy_error: {exc}"
                _write_policy_trace(
                    policy_trace_path,
                    {
                        "name": prompt_case.name,
                        "prompt": prompt_case.prompt,
                        "seed": seed,
                        "policy_name": policy_name,
                        "error": str(exc),
                    },
                )
                _finalize_policy_outputs(
                    work_dir=policy_work_dir,
                    policy_trace_path=None,
                    frames_dir=frames_dir,
                    base_name=base_name,
                    save_frames=save_frames,
                )
        else:
            policy_success = False
            _write_policy_trace(
                policy_trace_path,
                {
                    "name": prompt_case.name,
                    "prompt": prompt_case.prompt,
                    "seed": seed,
                    "policy_name": policy_name,
                    "skipped": "validation_failed",
                    "validation": None if validation is None else validation.model_dump(),
                },
            )
        if policy_success is False and failure_reason is None:
            failure_reason = "policy_timeout" if policy_timeout else "policy_failed"

    trace_payload = {
        "name": prompt_case.name,
        "prompt": prompt_case.prompt,
        "seed": seed,
        "request": None if request is None else request.model_dump(),
        "scene": None if scene is None else scene.model_dump(),
        "parse_success": parse_success,
        "generation_success": generation_success,
        "validation": None if validation is None else validation.model_dump(),
        "solve": None if solve is None else solve.model_dump(),
        "policy_name": policy_name,
        "policy_success": policy_success,
        "policy_steps": policy_steps,
        "policy_reward": policy_reward,
        "policy_timeout": policy_timeout,
    }
    _write_trace(trace_path, trace_payload)

    if (
        policy_name is not None
        and policy_trace_path is not None
        and policy_trace_path.exists() is False
    ):
        _write_policy_trace(
            policy_trace_path,
            {
                "name": prompt_case.name,
                "prompt": prompt_case.prompt,
                "seed": seed,
                "policy_name": policy_name,
                "policy_success": policy_success,
                "policy_steps": policy_steps,
                "policy_reward": policy_reward,
                "policy_timeout": policy_timeout,
                "policy_result": policy_result,
            },
        )

    return WorldResult(
        name=prompt_case.name,
        prompt=prompt_case.prompt,
        seed=seed,
        parse_success=parse_success,
        generation_success=generation_success,
        validation_success=validation_success,
        solve_success=solve_success,
        steps=solve_steps if solve is not None else 0,
        failure_reason=failure_reason,
        policy_name=policy_name,
        policy_success=policy_success,
        policy_steps=policy_steps,
        policy_reward=policy_reward,
        policy_timeout=policy_timeout,
        spec_path=str(scene_path),
        screenshot_path=str(screenshot_path),
        trace_path=str(trace_path),
        validator_report_path=str(validator_report_path) if validation is not None else None,
        policy_trace_path=str(policy_trace_path) if policy_trace_path is not None else None,
        validation=validation,
        solve=solve,
    )


def _make_policy(
    policy_name: str,
    *,
    seed: int,
    llm_provider: str,
    model: str,
) -> Policy:
    if policy_name == "random":
        return RandomPolicy(seed=seed)
    if policy_name == "scripted":
        return ScriptedPolicy()
    if policy_name == "llm":
        return LLMPolicy(provider=llm_provider, model=model)
    if policy_name in {"vision_stub", "vision_policy_stub"}:
        return VisionPolicyStub()
    msg = f"unsupported policy for batch evaluation: {policy_name}"
    raise ValueError(msg)


def _run_policy_episode(
    scene: SceneSpec,
    policy: Policy,
    *,
    obs_mode: str,
    reward_mode: str,
    obs_radius: int,
    max_steps: int,
    save_frames: bool,
    save_dir: Path,
) -> PolicyRunResult:
    env = InfEnv(
        scene,
        obs_mode=obs_mode,
        reward_mode=reward_mode,
        max_steps=max_steps,
        obs_radius=obs_radius,
    )
    try:
        runner = PolicyRunner(
            env,
            policy,
            max_steps=max_steps,
            save_frames=save_frames,
            save_dir=save_dir,
        )
        return runner.run()
    finally:
        env.close()


def _store_scene_artifacts(
    scene: SceneSpec,
    *,
    scene_path: Path,
    spec_copy_path: Path,
    screenshot_path: Path,
    staging_dir: Path,
) -> None:
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    try:
        staged_spec, staged_preview = write_scene_artifacts(scene, staging_dir)
        spec_text = staged_spec.read_text(encoding="utf-8")
        scene_path.write_text(spec_text, encoding="utf-8")
        spec_copy_path.write_text(spec_text, encoding="utf-8")
        shutil.move(str(staged_preview), screenshot_path)
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)


def _finalize_policy_outputs(
    *,
    work_dir: Path,
    policy_trace_path: Path | None,
    frames_dir: Path,
    base_name: str,
    save_frames: bool,
) -> None:
    if policy_trace_path is not None:
        work_trace = work_dir / "trace.json"
        if work_trace.exists():
            shutil.move(str(work_trace), policy_trace_path)

    if save_frames:
        work_frames = work_dir / "frames"
        if work_frames.exists():
            final_frames_dir = frames_dir / base_name
            if final_frames_dir.exists():
                shutil.rmtree(final_frames_dir)
            shutil.move(str(work_frames), final_frames_dir)

    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)


def _write_trace(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")


def _write_policy_trace(path: Path | None, payload: dict[str, object]) -> None:
    if path is None:
        return
    _write_trace(path, payload)


def _write_validator_report(path: Path, report: ValidationReport) -> None:
    path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")


def _compute_metrics(prompt_cases: list[PromptCase], worlds: list[WorldResult]) -> BatchMetrics:
    num_worlds = len(worlds)
    failures = Counter(world.failure_reason for world in worlds if world.failure_reason is not None)
    solved_steps = [world.steps for world in worlds if world.solve_success]
    policy_worlds = [world for world in worlds if world.policy_name is not None]
    policy_successes = [world for world in policy_worlds if world.policy_success]
    successful_policy_steps = [world.policy_steps for world in policy_successes]
    policy_rewards = [world.policy_reward for world in policy_worlds]
    policy_timeouts = [world for world in policy_worlds if world.policy_timeout]
    return BatchMetrics(
        num_prompts=len(prompt_cases),
        num_worlds=num_worlds,
        parse_success_rate=_rate(sum(world.parse_success for world in worlds), num_worlds),
        validation_success_rate=_rate(
            sum(world.validation_success for world in worlds),
            num_worlds,
        ),
        solve_success_rate=_rate(sum(world.solve_success for world in worlds), num_worlds),
        average_steps=fmean(solved_steps) if solved_steps else 0.0,
        generation_success_rate=_rate(
            sum(world.generation_success for world in worlds),
            num_worlds,
        ),
        policy_success_rate=_rate(len(policy_successes), num_worlds) if policy_worlds else 0.0,
        average_steps_to_success=fmean(successful_policy_steps) if successful_policy_steps else 0.0,
        average_reward=fmean(policy_rewards) if policy_rewards else 0.0,
        timeout_rate=_rate(len(policy_timeouts), num_worlds) if policy_worlds else 0.0,
        failure_reasons={reason: count for reason, count in failures.items() if reason is not None},
    )


def _reward_scalar(reward: float | dict[str, int]) -> float:
    if isinstance(reward, dict):
        return float(sum(reward.values()))
    return float(reward)


def _rate(num_successes: int, total: int) -> float:
    return 0.0 if total == 0 else num_successes / total


def _summary_markdown(result: BatchResult) -> str:
    metrics = result.metrics
    lines = [
        "# Batch Summary",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| num_prompts | {metrics.num_prompts} |",
        f"| num_worlds | {metrics.num_worlds} |",
        f"| parse_success_rate | {metrics.parse_success_rate:.2%} |",
        f"| generation_success_rate | {metrics.generation_success_rate:.2%} |",
        f"| validation_success_rate | {metrics.validation_success_rate:.2%} |",
        f"| solve_success_rate | {metrics.solve_success_rate:.2%} |",
        f"| average_steps | {metrics.average_steps:.2f} |",
    ]
    if result.policy_name is not None:
        lines.extend(
            [
                f"| policy_name | {result.policy_name} |",
                f"| obs_mode | {result.obs_mode} |",
                f"| reward_mode | {result.reward_mode} |",
                f"| save_frames | {result.save_frames} |",
                f"| policy_success_rate | {metrics.policy_success_rate:.2%} |",
                f"| average_steps_to_success | {metrics.average_steps_to_success:.2f} |",
                f"| average_reward | {metrics.average_reward:.2f} |",
                f"| timeout_rate | {metrics.timeout_rate:.2%} |",
            ]
        )
    lines.extend(
        [
            "",
            "## Failure Reasons",
            "",
        ]
    )
    if metrics.failure_reasons:
        for reason, count in sorted(metrics.failure_reasons.items()):
            lines.append(f"- `{reason}`: {count}")
    else:
        lines.append("- none")

    lines.extend(
        [
            "",
            "## Worlds",
            "",
            "| Name | Seed | Parse | Generate | Validate | Solve | Policy | Steps |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for world in result.worlds:
        lines.append(
            f"| {world.name} | {world.seed} | "
            f"{'yes' if world.parse_success else 'no'} | "
            f"{'yes' if world.generation_success else 'no'} | "
            f"{'yes' if world.validation_success else 'no'} | "
            f"{'yes' if world.solve_success else 'no'} | "
            f"{'yes' if world.policy_success else ('n/a' if world.policy_success is None else 'no')} | "
            f"{world.steps} |"
        )
    lines.append("")
    return "\n".join(lines)

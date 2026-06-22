"""Generation-only batch tooling for synthesized MiniGrid environments."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel
from pydantic import ConfigDict

from infenv.artifacts import save_frame
from infenv.artifacts import write_json
from infenv.artifacts import write_text
from infenv.catalog import list_env_ids
from infenv.compiler import compile_task
from infenv.compiler import extract_requested_dimensions
from infenv.llm import _extract_command
from infenv.llm import _infer_task_shape
from infenv.llm import default_planner_model
from infenv.llm import make_llm_client
from infenv.planner import make_planner
from infenv.progress import track
from infenv.prompt_suite import PromptCase
from infenv.prompt_suite import load_prompt_cases
from infenv.runtime import MiniGridRuntime
from infenv.specs import ResolvedEnvSpec
from infenv.validate_agent import ValidationCheck


class GenerateBatchCaseResult(BaseModel):
    """Outcome for one prompt/seed pair."""

    model_config = ConfigDict(extra="forbid")

    name: str
    prompt: str
    seed: int
    task_path: str
    resolved_path: str
    preview_path: str | None = None
    validation_path: str
    validation_passed: bool
    env_id: str | None = None
    template: str | None = None
    failure_reason: str | None = None


class GenerateBatchMetrics(BaseModel):
    """Aggregate metrics for generation-only runs."""

    model_config = ConfigDict(extra="forbid")

    num_prompts: int
    num_runs: int
    planner_success_rate: float
    validation_success_rate: float
    artifact_success_rate: float


class GenerateBatchResult(BaseModel):
    """Full generation batch output payload."""

    model_config = ConfigDict(extra="forbid")

    output_dir: str
    prompts_path: str
    seeds: list[int]
    llm_provider: str
    model: str
    metrics: GenerateBatchMetrics
    cases: list[GenerateBatchCaseResult]


def run_generate_batch(
    prompts_path: Path,
    seeds: list[int],
    *,
    save_dir: Path | None = None,
    llm_provider: Literal["openai", "mock"] = "openai",
    model: str | None = None,
    no_progress: bool = False,
) -> GenerateBatchResult:
    """Generate environment specs for a prompt suite without running a policy."""

    model = model or default_planner_model()
    prompt_cases = load_prompt_cases(prompts_path)
    output_dir = _make_output_dir(save_dir)
    cases_dir = output_dir / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)

    jobs = [(prompt_case, seed) for prompt_case in prompt_cases for seed in seeds]
    case_results: list[GenerateBatchCaseResult] = []
    for prompt_case, seed in track(
        jobs,
        total=len(jobs),
        desc="generate-batch",
        disable=no_progress,
    ):
        case_results.append(
            _generate_case(
                prompt_case=prompt_case,
                seed=seed,
                cases_dir=cases_dir,
                llm_provider=llm_provider,
                model=model,
            )
        )

    metrics = _compute_metrics(prompt_cases, case_results)
    result = GenerateBatchResult(
        output_dir=str(output_dir),
        prompts_path=str(prompts_path),
        seeds=seeds,
        llm_provider=llm_provider,
        model=model,
        metrics=metrics,
        cases=case_results,
    )

    write_json(output_dir / "results.json", result)
    write_text(output_dir / "summary.md", _summary_markdown(result))
    return result


def validate_generated_env_spec(resolved: ResolvedEnvSpec) -> list[ValidationCheck]:
    """Validate a generated environment spec before it is handed to a policy."""

    checks: list[ValidationCheck] = [_validate_prompt_intent(resolved)]

    if resolved.scene is None:
        known_env_ids = set(list_env_ids())
        checks.append(
            ValidationCheck(
                name="env_id_known",
                passed=resolved.env_id in known_env_ids,
                message=f"env_id={resolved.env_id}",
            )
        )
    else:
        checks.append(
            ValidationCheck(
                name="custom_scene_present",
                passed=True,
                message="custom scene provided",
            )
        )
        checks.extend(_validate_custom_scene_bounds(resolved))

    try:
        env = MiniGridRuntime(resolved, obs_mode="text")
        try:
            obs, info = env.reset()
            checks.append(
                ValidationCheck(
                    name="runtime_reset",
                    passed=obs is not None and info.get("env_id") is not None,
                    message="environment reset succeeded",
                )
            )
            frame = env.render()
            checks.append(
                ValidationCheck(
                    name="runtime_render",
                    passed=frame is not None,
                    message="environment render succeeded",
                )
            )
        finally:
            env.close()
    except Exception as exc:
        checks.append(
            ValidationCheck(
                name="runtime_reset",
                passed=False,
                message=str(exc),
            )
        )

    return checks


def _validate_prompt_intent(resolved: ResolvedEnvSpec) -> ValidationCheck:
    prompt = resolved.task.prompt
    command = _extract_command(prompt)
    expected_template, _, _, _ = _infer_task_shape(command)
    actual_template = resolved.task.template
    requested_width, requested_height = extract_requested_dimensions(command)

    if expected_template == "empty":
        return ValidationCheck(
            name="prompt_intent_preserved",
            passed=True,
            message=f"prompt intent ambiguous; actual={actual_template}",
        )

    if actual_template == expected_template:
        return ValidationCheck(
            name="prompt_intent_preserved",
            passed=True,
            message=f"expected={expected_template} actual={actual_template}",
        )

    # Allow custom layouts when explicit dimensions may force a stock miss.
    if (
        actual_template == "custom"
        and (requested_width is not None or requested_height is not None)
    ):
        return ValidationCheck(
            name="prompt_intent_preserved",
            passed=True,
            message=f"expected={expected_template} actual=custom (dimension-forced custom layout)",
        )

    return ValidationCheck(
        name="prompt_intent_preserved",
        passed=False,
        message=f"expected={expected_template} actual={actual_template}",
    )


def _generate_case(
    *,
    prompt_case: PromptCase,
    seed: int,
    cases_dir: Path,
    llm_provider: Literal["openai", "mock"],
    model: str,
) -> GenerateBatchCaseResult:
    run_dir = cases_dir / f"{_slugify(prompt_case.name)}_seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    write_text(run_dir / "command.txt", prompt_case.prompt + "\n")

    failure_reason: str | None = None
    validation_checks: list[ValidationCheck] = []
    task_path = run_dir / "task_spec.json"
    resolved_path = run_dir / "resolved_env_spec.json"
    validation_path = run_dir / "validation_report.json"
    preview_path = run_dir / "preview.png"

    try:
        planner_llm = make_llm_client(llm_provider, model, role="planner")
        planner = make_planner(llm_provider, planner_llm)
        task = planner.plan(prompt_case.prompt, seed=seed)
        resolved = compile_task(task)
        write_json(task_path, task)
        write_json(resolved_path, resolved)
        validation_checks = validate_generated_env_spec(resolved)
        write_json(validation_path, [check.model_dump(mode="json") for check in validation_checks])

        env = MiniGridRuntime(resolved, obs_mode="text")
        try:
            env.reset()
            frame = env.render()
            if frame is not None:
                save_frame(preview_path, frame)
        finally:
            env.close()

        return GenerateBatchCaseResult(
            name=prompt_case.name,
            prompt=prompt_case.prompt,
            seed=seed,
            task_path=str(task_path),
            resolved_path=str(resolved_path),
            preview_path=str(preview_path) if preview_path.exists() else None,
            validation_path=str(validation_path),
            validation_passed=all(check.passed for check in validation_checks),
            env_id=resolved.env_id,
            template=resolved.template,
        )
    except Exception as exc:
        failure_reason = str(exc)
        write_json(
            validation_path,
            [
                ValidationCheck(
                    name="generation_failed",
                    passed=False,
                    message=failure_reason,
                ).model_dump(mode="json")
            ],
        )
        return GenerateBatchCaseResult(
            name=prompt_case.name,
            prompt=prompt_case.prompt,
            seed=seed,
            task_path=str(task_path),
            resolved_path=str(resolved_path),
            preview_path=str(preview_path) if preview_path.exists() else None,
            validation_path=str(validation_path),
            validation_passed=False,
            env_id=None,
            template=None,
            failure_reason=failure_reason,
        )


def _validate_custom_scene_bounds(resolved: ResolvedEnvSpec) -> list[ValidationCheck]:
    scene = resolved.scene
    if scene is None:
        return []

    checks: list[ValidationCheck] = []
    width = int(scene.width)
    height = int(scene.height)
    checks.append(
        ValidationCheck(
            name="custom_scene_dimensions",
            passed=width > 0 and height > 0,
            message=f"width={width} height={height}",
        )
    )
    agent_x, agent_y = scene.agent_pos
    checks.append(
        ValidationCheck(
            name="custom_scene_agent_bounds",
            passed=0 <= agent_x < width and 0 <= agent_y < height,
            message=f"agent_pos={scene.agent_pos}",
        )
    )
    object_bounds = all(0 <= obj.x < width and 0 <= obj.y < height for obj in scene.objects)
    checks.append(
        ValidationCheck(
            name="custom_scene_object_bounds",
            passed=object_bounds,
            message=f"objects={len(scene.objects)}",
        )
    )
    return checks


def _make_output_dir(save_dir: Path | None) -> Path:
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        return save_dir
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path("outputs") / f"generated_batch_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _compute_metrics(
    prompt_cases: list[PromptCase],
    case_results: list[GenerateBatchCaseResult],
) -> GenerateBatchMetrics:
    total = len(case_results)
    planner_success = sum(1 for case in case_results if case.failure_reason is None)
    validation_success = sum(1 for case in case_results if case.validation_passed)
    artifact_success = sum(
        1
        for case in case_results
        if Path(case.task_path).exists()
        and Path(case.resolved_path).exists()
        and Path(case.validation_path).exists()
        and (case.preview_path is not None and Path(case.preview_path).exists())
    )
    return GenerateBatchMetrics(
        num_prompts=len(prompt_cases),
        num_runs=total,
        planner_success_rate=_rate(planner_success, total),
        validation_success_rate=_rate(validation_success, total),
        artifact_success_rate=_rate(artifact_success, total),
    )


def _rate(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def _summary_markdown(result: GenerateBatchResult) -> str:
    lines = ["# Generation Batch Summary", ""]
    lines.append(f"- prompts: {result.metrics.num_prompts}")
    lines.append(f"- runs: {result.metrics.num_runs}")
    lines.append(f"- planner_success_rate: {result.metrics.planner_success_rate:.2%}")
    lines.append(f"- validation_success_rate: {result.metrics.validation_success_rate:.2%}")
    lines.append(f"- artifact_success_rate: {result.metrics.artifact_success_rate:.2%}")
    lines.append("")
    for case in result.cases:
        status = "passed" if case.validation_passed else "failed"
        lines.append(f"- {case.name} seed={case.seed}: {status} template={case.template}")
        if case.failure_reason:
            lines.append(f"  - failure: {case.failure_reason}")
    return "\n".join(lines) + "\n"


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower())
    return slug.strip("_") or "case"

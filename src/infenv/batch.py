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
from infenv.generator import write_scene_artifacts
from infenv.parser import parse_prompt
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
    validation_success: bool
    solve_success: bool
    steps: int = 0
    failure_reason: str | None = None
    spec_path: str | None = None
    screenshot_path: str | None = None
    trace_path: str | None = None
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
    failure_reasons: dict[str, int] = Field(default_factory=dict)


class BatchResult(BaseModel):
    """Full batch output payload."""

    model_config = ConfigDict(extra="forbid")

    output_dir: str
    prompts_path: str
    seeds: list[int]
    metrics: BatchMetrics
    worlds: list[WorldResult]


def run_batch(
    prompts_path: Path,
    seeds: list[int],
    *,
    save_dir: Path | None = None,
) -> BatchResult:
    """Run batch evaluation across prompt cases and seeds."""
    prompt_cases = _load_prompt_cases(prompts_path)
    output_dir = _make_output_dir(save_dir)
    screenshots_dir = output_dir / "screenshots"
    specs_dir = output_dir / "specs"
    traces_dir = output_dir / "traces"
    for directory in (screenshots_dir, specs_dir, traces_dir):
        directory.mkdir(parents=True, exist_ok=True)

    worlds: list[WorldResult] = []
    for prompt_case in prompt_cases:
        for seed in seeds:
            worlds.append(
                _evaluate_world(
                    prompt_case=prompt_case,
                    seed=seed,
                    screenshots_dir=screenshots_dir,
                    specs_dir=specs_dir,
                    traces_dir=traces_dir,
                )
            )

    metrics = _compute_metrics(prompt_cases, worlds)
    result = BatchResult(
        output_dir=str(output_dir),
        prompts_path=str(prompts_path),
        seeds=seeds,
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
        ("validation_success_rate", f"{result.metrics.validation_success_rate:.2%}"),
        ("solve_success_rate", f"{result.metrics.solve_success_rate:.2%}"),
        ("average_steps", f"{result.metrics.average_steps:.2f}"),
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
    screenshots_dir: Path,
    specs_dir: Path,
    traces_dir: Path,
) -> WorldResult:
    base_name = f"{prompt_case.name}_seed{seed}"
    try:
        request = parse_prompt(prompt_case.prompt, seed=seed)
        scene = SceneSpec.model_validate_json(
            generate_and_store_scene(base_name, request, screenshots_dir, specs_dir).read_text(
                encoding="utf-8"
            )
        )
        validation = validate_scene(scene)
        solve = solve_scene(scene) if validation.valid else None
        failure_reason = None
        solve_success = False
        steps = 0
        if validation.valid and solve is not None:
            solve_success = solve.success
            steps = solve.steps
            if not solve.success:
                failure_reason = solve.failure_reason or "solve_failed"
        else:
            failure_reason = "validation_failed"

        trace_path = traces_dir / f"{base_name}.json"
        trace_payload = {
            "name": prompt_case.name,
            "prompt": prompt_case.prompt,
            "seed": seed,
            "validation": validation.model_dump(),
            "solve": None if solve is None else solve.model_dump(),
        }
        trace_path.write_text(json.dumps(trace_payload, indent=2) + "\n", encoding="utf-8")

        return WorldResult(
            name=prompt_case.name,
            prompt=prompt_case.prompt,
            seed=seed,
            parse_success=True,
            validation_success=validation.valid,
            solve_success=solve_success,
            steps=steps,
            failure_reason=failure_reason,
            spec_path=str(specs_dir / f"{base_name}.json"),
            screenshot_path=str(screenshots_dir / f"{base_name}.png"),
            trace_path=str(trace_path),
            validation=validation,
            solve=solve,
        )
    except Exception as exc:
        failure_reason = f"parse_error: {exc}"
        trace_path = traces_dir / f"{base_name}.json"
        trace_path.write_text(
            json.dumps(
                {
                    "name": prompt_case.name,
                    "prompt": prompt_case.prompt,
                    "seed": seed,
                    "error": str(exc),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return WorldResult(
            name=prompt_case.name,
            prompt=prompt_case.prompt,
            seed=seed,
            parse_success=False,
            validation_success=False,
            solve_success=False,
            failure_reason=failure_reason,
            trace_path=str(trace_path),
        )


def generate_and_store_scene(
    base_name: str,
    request,
    screenshots_dir: Path,
    specs_dir: Path,
) -> Path:
    """Generate scene artifacts and move them into batch output folders."""
    from infenv.generator import generate_scene

    staging_dir = specs_dir / f".{base_name}"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    scene = generate_scene(request)
    staged_spec, staged_preview = write_scene_artifacts(scene, staging_dir)
    final_spec = specs_dir / f"{base_name}.json"
    final_screenshot = screenshots_dir / f"{base_name}.png"
    shutil.move(str(staged_spec), final_spec)
    shutil.move(str(staged_preview), final_screenshot)
    staging_dir.rmdir()
    return final_spec


def _compute_metrics(prompt_cases: list[PromptCase], worlds: list[WorldResult]) -> BatchMetrics:
    num_worlds = len(worlds)
    failures = Counter(world.failure_reason for world in worlds if world.failure_reason is not None)
    solved_steps = [world.steps for world in worlds if world.solve_success]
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
        failure_reasons={reason: count for reason, count in failures.items() if reason is not None},
    )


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
        f"| validation_success_rate | {metrics.validation_success_rate:.2%} |",
        f"| solve_success_rate | {metrics.solve_success_rate:.2%} |",
        f"| average_steps | {metrics.average_steps:.2f} |",
        "",
        "## Failure Reasons",
        "",
    ]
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
            "| Name | Seed | Parse | Validate | Solve | Steps |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for world in result.worlds:
        lines.append(
            f"| {world.name} | {world.seed} | "
            f"{'yes' if world.parse_success else 'no'} | "
            f"{'yes' if world.validation_success else 'no'} | "
            f"{'yes' if world.solve_success else 'no'} | "
            f"{world.steps} |"
        )
    lines.append("")
    return "\n".join(lines)

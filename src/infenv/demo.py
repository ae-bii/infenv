"""Curated reviewer demo runner."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from infenv.agent import SolveResult, solve_scene
from infenv.generator import write_scene_artifacts
from infenv.parser import parse_prompt
from infenv.schema import SceneSpec


DEMO_PROMPT = (
    "make a two-room warehouse with a red locked door, a red key in the first room, "
    "and a can on a table in the second room. Goal: pick up the can."
)
DEMO_SEED = 2
DEFAULT_OUTPUT_DIR = Path("outputs/demo")


class DemoResult(BaseModel):
    """Summary of the curated reviewer demo run."""

    model_config = ConfigDict(extra="forbid")

    prompt: str
    seed: int
    spec_path: str
    preview_path: str
    trace_path: str
    verifier_success: bool
    steps: int


def run_demo(output_dir: Path = DEFAULT_OUTPUT_DIR) -> DemoResult:
    """Generate, solve, and save the reviewer demo artifacts."""
    scene = _build_demo_scene()
    spec_path, preview_path = write_scene_artifacts(scene, output_dir)
    solve_result = solve_scene(scene)
    trace_path = output_dir / "trace.json"
    trace_path.write_text(
        json.dumps(_trace_payload(scene, solve_result), indent=2) + "\n",
        encoding="utf-8",
    )

    return DemoResult(
        prompt=DEMO_PROMPT,
        seed=DEMO_SEED,
        spec_path=str(spec_path),
        preview_path=str(preview_path),
        trace_path=str(trace_path),
        verifier_success=solve_result.success,
        steps=solve_result.steps,
    )


def format_demo_summary(result: DemoResult) -> str:
    """Format the exact reviewer-facing demo summary."""
    status = "SUCCESS" if result.verifier_success else "FAILURE"
    return "\n".join(
        [
            "Demo complete.",
            f"Generated world: {result.spec_path}",
            f"Screenshot: {result.preview_path}",
            f"Trace: {result.trace_path}",
            f"Verifier: {status}",
        ]
    )


def _build_demo_scene() -> SceneSpec:
    request = parse_prompt(DEMO_PROMPT, seed=DEMO_SEED)
    from infenv.generator import generate_scene

    return generate_scene(request)


def _trace_payload(scene: SceneSpec, solve_result: SolveResult) -> dict[str, object]:
    return {
        "prompt": DEMO_PROMPT,
        "seed": DEMO_SEED,
        "scene_name": scene.name,
        "goal": solve_result.goal,
        "success": solve_result.success,
        "steps": solve_result.steps,
        "actions": solve_result.actions,
        "events": solve_result.events,
        "failure_reason": solve_result.failure_reason,
    }

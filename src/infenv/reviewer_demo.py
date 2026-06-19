"""Reviewer-facing policy attachment demo."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict

from infenv.env import InfEnv
from infenv.generator import generate_scene, write_scene_artifacts
from infenv.parser import parse_prompt
from infenv.policies import ReplayPolicy, ScriptedPolicy, VisionPolicyStub
from infenv.runner import PolicyRunner
from infenv.schema import SceneSpec
from infenv.validator import ValidationReport
from infenv.validator import validate_scene


DEMO_PROMPT = (
    "make a two-room warehouse with a red locked door, a red key in the first room, "
    "and a can on a table in the second room. Goal: pick up the can."
)
DEMO_SEED = 2
DEFAULT_OUTPUT_DIR = Path("outputs/reviewer_demo")


class DemoPolicyRun(BaseModel):
    """One policy attachment run in the reviewer demo."""

    model_config = ConfigDict(extra="forbid")

    name: str
    success: bool
    timeout: bool
    steps: int
    trace_path: str
    frames_dir: str | None = None


class ReviewerDemoResult(BaseModel):
    """Summary of the reviewer demo."""

    model_config = ConfigDict(extra="forbid")

    prompt: str
    seed: int
    spec_path: str
    preview_path: str
    generation_success: bool
    validation_success: bool
    scripted_from_prompt: DemoPolicyRun
    scripted_from_scene: DemoPolicyRun
    vision_stub: DemoPolicyRun
    replay: DemoPolicyRun
    validation_report: ValidationReport


def run_reviewer_demo(output_dir: Path = DEFAULT_OUTPUT_DIR) -> ReviewerDemoResult:
    """Generate a scene and run attachment smoke tests against it."""
    output_dir.mkdir(parents=True, exist_ok=True)
    scene = _build_scene()
    spec_path, preview_path = write_scene_artifacts(scene, output_dir)
    validation_report = validate_scene(scene)

    scripted_from_prompt = _run_policy(
        scene,
        ScriptedPolicy(),
        name="scripted_from_prompt",
        save_dir=output_dir / "scripted_from_prompt",
        obs_mode="symbolic",
        reward_mode="sparse",
        max_steps=60,
    )

    scene_path = output_dir / "scene_spec.json"
    scene_path.write_text(scene.model_dump_json(indent=2) + "\n", encoding="utf-8")
    loaded_scene = SceneSpec.model_validate_json(scene_path.read_text(encoding="utf-8"))

    scripted_from_scene = _run_policy(
        loaded_scene,
        ScriptedPolicy(),
        name="scripted_from_scene",
        save_dir=output_dir / "scripted_from_scene",
        obs_mode="symbolic",
        reward_mode="sparse",
        max_steps=60,
    )

    vision_stub = _run_policy(
        loaded_scene,
        VisionPolicyStub(),
        name="vision_stub",
        save_dir=output_dir / "vision_stub",
        obs_mode="rgb",
        reward_mode="sparse",
        max_steps=60,
        save_frames=True,
    )

    replay = _run_replay(
        loaded_scene,
        Path(scripted_from_scene.trace_path),
        output_dir / "replay",
    )

    result = ReviewerDemoResult(
        prompt=DEMO_PROMPT,
        seed=DEMO_SEED,
        spec_path=str(spec_path),
        preview_path=str(preview_path),
        generation_success=True,
        validation_success=validation_report.valid,
        scripted_from_prompt=scripted_from_prompt,
        scripted_from_scene=scripted_from_scene,
        vision_stub=vision_stub,
        replay=replay,
        validation_report=validation_report,
    )
    (output_dir / "summary.json").write_text(
        result.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    return result


def format_reviewer_demo_summary(result: ReviewerDemoResult) -> str:
    """Render the reviewer demo summary."""
    lines = [
        "Reviewer demo complete.",
        f"Generated scene: {result.spec_path}",
        f"Preview: {result.preview_path}",
        f"Validation: {'passed' if result.validation_success else 'failed'}",
        "",
        "Policy runs:",
        _policy_line(result.scripted_from_prompt),
        _policy_line(result.scripted_from_scene),
        _policy_line(result.vision_stub),
        _policy_line(result.replay),
        "",
        "Artifacts:",
        f"- {result.scripted_from_prompt.trace_path}",
        f"- {result.scripted_from_scene.trace_path}",
        f"- {result.vision_stub.trace_path}",
        f"- {result.replay.trace_path}",
    ]
    if result.vision_stub.frames_dir is not None:
        lines.append(f"- {result.vision_stub.frames_dir}")
    return "\n".join(lines)


def _build_scene() -> SceneSpec:
    request = parse_prompt(DEMO_PROMPT, seed=DEMO_SEED)
    return generate_scene(request)


def _run_policy(
    scene: SceneSpec,
    policy,
    *,
    name: str,
    save_dir: Path,
    obs_mode: str,
    reward_mode: str,
    max_steps: int,
    save_frames: bool = False,
) -> DemoPolicyRun:
    env = InfEnv(scene, obs_mode=obs_mode, reward_mode=reward_mode, max_steps=max_steps)
    try:
        runner = PolicyRunner(
            env,
            policy,
            max_steps=max_steps,
            save_frames=save_frames,
            save_dir=save_dir,
        )
        result = runner.run()
    finally:
        env.close()

    trace_path = save_dir / "trace.json"
    final_info = result["final_info"]
    return DemoPolicyRun(
        name=name,
        success=bool(result["success"]),
        timeout=bool(final_info.get("truncated", False)),
        steps=int(result["steps"]),
        trace_path=str(trace_path),
        frames_dir=str(save_dir / "frames") if save_frames else None,
    )


def _run_replay(scene: SceneSpec, trace_path: Path, save_dir: Path) -> DemoPolicyRun:
    return _run_policy(
        scene,
        ReplayPolicy(trace_path),
        name="replay",
        save_dir=save_dir,
        obs_mode="symbolic",
        reward_mode="sparse",
        max_steps=60,
        save_frames=True,
    )


def _policy_line(result: DemoPolicyRun) -> str:
    return (
        f"- {result.name}: success={result.success}, timeout={result.timeout}, steps={result.steps}"
    )

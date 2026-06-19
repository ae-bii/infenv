"""Policy-attachment demo for the SPEC2 final phase."""

from __future__ import annotations

import shutil
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from infenv.env import InfEnv
from infenv.generator import generate_scene, write_scene_artifacts
from infenv.parser import parse_prompt
from infenv.policies import RandomPolicy, ScriptedPolicy, VisionPolicyStub
from infenv.runner import PolicyRunner
from infenv.schema import SceneSpec


DEMO_PROMPT = (
    "make a two-room warehouse with a red locked door, a red key in the first room, "
    "and a can on a table in the second room. Goal: pick up the can."
)
DEMO_SEED = 2
DEFAULT_OUTPUT_DIR = Path("outputs/demo_policy")
POLICY_ORDER = ("scripted", "random", "vision_stub")


class PolicyDemoResult(BaseModel):
    """Summary of the policy attachment demo."""

    model_config = ConfigDict(extra="forbid")

    prompt: str
    seed: int
    spec_path: str
    preview_path: str
    policy_results: list["PolicyRunSummary"]


class PolicyRunSummary(BaseModel):
    """One policy evaluation from the demo."""

    model_config = ConfigDict(extra="forbid")

    policy: str
    success: bool
    steps: int
    timeout: bool
    trace_path: str


def run_policy_attachment_demo(output_dir: Path = DEFAULT_OUTPUT_DIR) -> PolicyDemoResult:
    """Generate one scene and run three different policies against it."""
    output_dir.mkdir(parents=True, exist_ok=True)
    scene = _build_demo_scene()
    spec_path, preview_path = write_scene_artifacts(scene, output_dir)

    policy_results = [_run_policy(scene, policy_name, output_dir) for policy_name in POLICY_ORDER]

    result = PolicyDemoResult(
        prompt=DEMO_PROMPT,
        seed=DEMO_SEED,
        spec_path=str(spec_path),
        preview_path=str(preview_path),
        policy_results=policy_results,
    )
    (output_dir / "summary.json").write_text(
        result.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    return result


def format_policy_attachment_summary(result: PolicyDemoResult) -> str:
    """Format the console summary for the policy attachment demo."""
    lines = [
        "Demo complete.",
        f"Generated scene: {result.spec_path}",
        "",
        "Policy results:",
    ]
    for policy_result in result.policy_results:
        timeout_text = f", timeout={policy_result.timeout}" if not policy_result.success else ""
        lines.append(
            f"- {policy_result.policy}: success={policy_result.success}, "
            f"steps={policy_result.steps}{timeout_text}"
        )
    lines.extend(
        [
            "",
            "Saved:",
        ]
    )
    for policy_result in result.policy_results:
        lines.append(f"- {policy_result.trace_path}")
    return "\n".join(lines)


def _build_demo_scene() -> SceneSpec:
    request = parse_prompt(DEMO_PROMPT, seed=DEMO_SEED)
    return generate_scene(request)


def _run_policy(scene: SceneSpec, policy_name: str, output_dir: Path) -> PolicyRunSummary:
    policy, obs_mode = _make_policy(policy_name)
    work_dir = output_dir / f".{policy_name}"
    work_dir.mkdir(parents=True, exist_ok=True)

    env = InfEnv(scene, obs_mode=obs_mode, reward_mode="sparse", max_steps=40)
    try:
        runner = PolicyRunner(env, policy, max_steps=40, save_dir=work_dir)
        result = runner.run()
    finally:
        env.close()

    trace_path = output_dir / f"{policy_name}_trace.json"
    work_trace = work_dir / "trace.json"
    if work_trace.exists():
        shutil.move(str(work_trace), trace_path)
    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)

    final_info = result["final_info"]
    return PolicyRunSummary(
        policy=policy_name,
        success=bool(result["success"]),
        steps=int(result["steps"]),
        timeout=bool(final_info.get("truncated", False)),
        trace_path=str(trace_path),
    )


def _make_policy(policy_name: str):
    if policy_name == "scripted":
        return ScriptedPolicy(), "symbolic"
    if policy_name == "random":
        return RandomPolicy(seed=DEMO_SEED), "symbolic"
    if policy_name == "vision_stub":
        return VisionPolicyStub(), "rgb"
    msg = f"unsupported demo policy: {policy_name}"
    raise ValueError(msg)


PolicyDemoResult.model_rebuild()

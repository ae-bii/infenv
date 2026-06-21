"""Reviewer-facing offline demo for the InfEnv harness."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal
from typing import cast

from infenv.agent_loop import AgentHarness
from infenv.artifacts import write_json
from infenv.artifacts import write_text
from infenv.catalog import TEMPLATE_CATALOG
from infenv.llm import default_planner_model
from infenv.policy_factory import make_policy
from infenv.progress import track
from infenv.runner import PolicyRunner
from infenv.runtime import MiniGridRuntime
from infenv.specs import AgentRunConfig
from infenv.specs import ResolvedEnvSpec
from infenv.specs import TaskSpec

DOOR_KEY_PROMPT = (
    "Create a locked room with a red key, a red door, and a goal behind the door. "
    "Navigate to the goal."
)
LAVA_PROMPT = (
    "Create a lava crossing environment where the agent must cross safely and reach the goal."
)
DYNAMIC_PROMPT = "Create a room with moving obstacles. Navigate to the goal while avoiding them."
DIRECT_ENV_ID = "MiniGrid-FourRooms-v0"


def main(argv: list[str] | None = None) -> int:
    """Run the reviewer demo harness."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm-provider", choices=["openai", "mock"], default="mock")
    parser.add_argument(
        "--model",
        default=default_planner_model(),
        help="Planner/navigator model name for LLM-backed runs.",
    )
    parser.add_argument("--save-dir", type=Path, default=Path("outputs/reviewer_demo"))
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args(argv)

    args.save_dir.mkdir(parents=True, exist_ok=True)

    demos = [
        ("doorkey", DOOR_KEY_PROMPT, None),
        ("lava", LAVA_PROMPT, None),
        ("dynamic", DYNAMIC_PROMPT, None),
        ("fourrooms", None, DIRECT_ENV_ID),
    ]

    runs: list[dict[str, object]] = []
    all_ok = True
    for name, prompt, env_id in track(
        demos,
        total=len(demos),
        desc="reviewer demo",
        disable=args.no_progress,
    ):
        if prompt is not None:
            run_summary = _run_prompt_demo(
                name=name,
                prompt=prompt,
                provider=args.llm_provider,
                model=args.model,
                output_dir=args.save_dir / name,
                no_progress=args.no_progress,
            )
        else:
            run_summary = _run_direct_env_demo(
                name=name,
                env_id=env_id or DIRECT_ENV_ID,
                model=args.model,
                output_dir=args.save_dir / name,
                no_progress=args.no_progress,
            )
        runs.append(run_summary)
        all_ok = all_ok and bool(run_summary["ok"])

    summary = {"runs": runs, "all_ok": all_ok}
    write_json(args.save_dir / "summary.json", summary)

    print("Reviewer demo complete.")
    print("")
    print("Runs:")
    for run in runs:
        print(
            f"- {run['name']}: env={run['env']}, steps={run['steps']}, artifacts={run['artifacts']}"
        )
    return 0 if all_ok else 1


def _run_prompt_demo(
    *,
    name: str,
    prompt: str,
    provider: Literal["openai", "mock"],
    model: str,
    output_dir: Path,
    no_progress: bool,
) -> dict[str, object]:
    config = AgentRunConfig(
        prompt=prompt,
        llm_provider=provider,  # type: ignore[arg-type]
        planner_model=model,
        navigator_model=model,
        max_steps=20,
        obs_mode="text",
        save_frames=True,
        show_progress=not no_progress,
    )
    result = AgentHarness().run(config, save_dir=output_dir)
    return _summarize_run(name=name, result=result, output_dir=output_dir)


def _run_direct_env_demo(
    *,
    name: str,
    env_id: str,
    model: str,
    output_dir: Path,
    no_progress: bool,
) -> dict[str, object]:
    template = _template_name_for_env_id(env_id)
    task = TaskSpec(
        prompt=env_id,
        mission=env_id,
        template=template,
        env_id=env_id,
        seed=0,
    )
    resolved = ResolvedEnvSpec(
        env_id=env_id,
        kwargs={},
        template=template,
        mission=env_id,
        seed=0,
        task=task,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    write_text(output_dir / "command.txt", f"demo direct env-id {env_id}\n")
    write_json(output_dir / "resolved_env_spec.json", resolved)
    env = MiniGridRuntime(resolved, obs_mode="text")
    try:
        runner = PolicyRunner(
            env,
            make_policy("mock", env=env, llm_provider="mock", model=model),
            max_steps=20,
            save_dir=output_dir,
            save_frames=True,
            show_progress=not no_progress,
        )
        result = runner.run()
    finally:
        env.close()

    return _summarize_run(
        name=name,
        result={"resolved": resolved.model_dump(mode="json"), "run": result},
        output_dir=output_dir,
    )


def _summarize_run(
    *,
    name: str,
    result: dict[str, object],
    output_dir: Path,
) -> dict[str, object]:
    resolved = cast(dict[str, object], result["resolved"])
    run = cast(dict[str, object], result["run"])
    env_id = resolved.get("env_id")
    steps = int(cast(int, run["steps"]))
    preview_path = output_dir / "preview.png"
    ok = (
        steps > 0
        and (output_dir / "trace.json").exists()
        and (output_dir / "summary.md").exists()
        and preview_path.exists()
    )
    return {
        "name": name,
        "env": env_id,
        "steps": steps,
        "artifacts": str(output_dir),
        "ok": ok,
    }


def _template_name_for_env_id(env_id: str) -> str:
    for template_name, info in TEMPLATE_CATALOG.items():
        if env_id in info.env_ids:
            return template_name
    return "custom"

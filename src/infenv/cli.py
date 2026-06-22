"""Cyclopts CLI for the InfEnv harness."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated
from typing import Literal

import cyclopts
from cyclopts import Parameter

from infenv.artifacts import save_frame, write_json, write_text
from infenv.catalog import TEMPLATE_CATALOG, get_template, list_env_ids, list_templates
from infenv.command_parser import parse_command
from infenv.compiler import compile_task
from infenv.llm import default_navigator_model
from infenv.llm import default_planner_model
from infenv.llm import make_llm_client
from infenv.planner import make_planner
from infenv.policy_factory import make_policy
from infenv.policies.replay_policy import ReplayPolicy
from infenv.runner import PolicyRunner
from infenv.specs import AgentRunConfig, ResolvedEnvSpec, TaskSpec

app = cyclopts.App(help="LLM-first text-to-MiniGrid environment harness.")

BatchPolicyName = Literal[
    "llm",
    "mock",
    "random",
    "pixel_stub",
    "vision_stub",
    "controller_stub",
]


@app.command
def agent(
    prompt: str,
    save_dir: Path,
    seed: int = 0,
    llm_provider: Literal["openai", "mock"] = "openai",
    planner_model: str | None = None,
    navigator_model: str | None = None,
    max_steps: int = 200,
    obs_mode: Literal["text", "symbolic", "rgb", "multimodal"] = "text",
    save_frames: bool = True,
    no_progress: bool = False,
) -> int:
    """Run the full planner -> env -> navigator harness."""

    from infenv.agent_loop import AgentHarness

    planner_model = planner_model or default_planner_model()
    navigator_model = navigator_model or default_navigator_model()
    config = AgentRunConfig(
        prompt=_normalize_env_prompt(prompt),
        seed=seed,
        llm_provider=llm_provider,
        planner_model=planner_model,
        navigator_model=navigator_model,
        max_steps=max_steps,
        obs_mode=obs_mode,
        save_frames=save_frames,
        show_progress=not no_progress,
    )
    result = AgentHarness().run(config, save_dir=save_dir)
    print(f"done: {save_dir}")
    print(f"env: {result['resolved']['env_id']}")
    print(f"steps: {result['run']['steps']}")
    print(f"planner plan: {save_dir / 'planner_plan.md'}")
    if "navigator_plan" in result["run"]:
        print(f"navigator plan: {save_dir / 'navigator_plan.md'}")
    print(f"trace: {save_dir / 'trace.json'}")
    return 0


@app.command(name="parse-command")
def parse_command_cli(
    prompt: str,
    llm_provider: Literal["openai", "mock"] = "openai",
    model: str | None = None,
    json_output: bool = False,
) -> int:
    """Parse a text command into a structured harness command."""

    command = parse_command(
        prompt,
        llm_provider=llm_provider,
        model=model or default_planner_model(),
    )
    if json_output:
        print(command.model_dump_json(indent=2))
    else:
        print(f"action: {command.action}")
        if command.prompt is not None:
            print(f"prompt: {command.prompt}")
    return 0


@app.command(name="compile")
def compile_command(
    prompt: str,
    seed: int = 0,
    llm_provider: Literal["openai", "mock"] = "openai",
    planner_model: str | None = None,
    json_output: bool = False,
) -> int:
    """Compile a text command into a concrete MiniGrid env spec."""

    normalized_prompt = _normalize_env_prompt(prompt)
    task = _plan_task(
        normalized_prompt,
        seed=seed,
        llm_provider=llm_provider,
        planner_model=planner_model,
    )
    resolved = compile_task(task)
    if json_output:
        print(resolved.model_dump_json(indent=2))
    else:
        print(f"env_id: {resolved.env_id}")
        print(f"template: {resolved.template}")
    return 0


@app.command
def generate(
    prompt: str,
    save_dir: Path,
    seed: int = 0,
    llm_provider: Literal["openai", "mock"] = "openai",
    planner_model: str | None = None,
    obs_mode: Literal["text", "symbolic", "rgb", "multimodal"] = "text",
) -> int:
    """Generate environment artifacts without running navigation."""

    from infenv.runtime import MiniGridRuntime

    planner_model = planner_model or default_planner_model()
    normalized_prompt = _normalize_env_prompt(prompt)
    save_dir.mkdir(parents=True, exist_ok=True)
    llm = make_llm_client(llm_provider, planner_model, role="planner")
    planner = make_planner(llm_provider, llm)
    task = planner.plan(normalized_prompt, seed=seed)
    resolved = compile_task(task)

    write_text(save_dir / "command.txt", normalized_prompt + "\n")
    write_json(save_dir / "task_spec.json", task)
    write_json(save_dir / "resolved_env_spec.json", resolved)

    env = MiniGridRuntime(resolved, obs_mode=obs_mode)
    try:
        env.reset()
        frame = env.render()
        if frame is not None:
            save_frame(save_dir / "preview.png", frame)
    finally:
        env.close()

    print(f"generated: {save_dir}")
    print(f"env: {resolved.env_id}")
    return 0


@app.command
def tui() -> int:
    """Launch the full-screen interactive harness."""

    from infenv.tui import run_tui

    return run_tui()


@app.command
def run(
    save_dir: Path,
    env_id: str | None = None,
    resolved_env_spec: Path | None = None,
    policy: Literal[
        "llm",
        "mock",
        "random",
        "keyboard",
        "vision_stub",
        "pixel_stub",
        "controller_stub",
        "replay",
    ] = "random",
    llm_provider: Literal["openai", "mock"] = "openai",
    model: str | None = None,
    obs_mode: Literal["text", "symbolic", "rgb", "multimodal"] = "text",
    max_steps: int = 200,
    trace: Path | None = None,
    render_live: bool = False,
    save_frames: bool = True,
    no_progress: bool = False,
) -> int:
    """Run a policy against an existing MiniGrid environment spec."""

    from infenv.runtime import MiniGridRuntime

    model = model or default_navigator_model()
    resolved = _load_resolved_env_spec(resolved_env_spec, env_id=env_id)
    save_dir.mkdir(parents=True, exist_ok=True)
    write_text(
        save_dir / "command.txt",
        _run_command_text(
            env_id=env_id,
            resolved_env_spec=resolved_env_spec,
            policy=policy,
            llm_provider=llm_provider,
            model=model,
        ),
    )
    write_json(save_dir / "resolved_env_spec.json", resolved)

    env = MiniGridRuntime(resolved, obs_mode=obs_mode)
    viewer = None
    try:
        policy_obj = make_policy(
            policy,
            env=env,
            llm_provider=llm_provider,
            model=model,
            trace_path=trace,
        )
        if render_live:
            from infenv.live_viewer import PygameFrameViewer

            viewer = PygameFrameViewer(window_title=f"InfEnv Run - {policy}")
        runner = PolicyRunner(
            env,
            policy_obj,
            max_steps=max_steps,
            save_dir=save_dir,
            save_frames=save_frames,
            show_progress=not no_progress,
            frame_callback=viewer.show if viewer is not None else None,
        )
        result = runner.run()
    finally:
        if viewer is not None:
            viewer.close()
        env.close()

    print(f"policy: {policy}")
    print(f"env: {result['env_id']}")
    print(f"steps: {result['steps']}")
    print(f"trace: {save_dir / 'trace.json'}")
    return 0


@app.command
def replay(
    save_dir: Path,
    resolved_env_spec: Path,
    trace: Path,
    obs_mode: Literal["text", "symbolic", "rgb", "multimodal"] = "text",
    max_steps: int = 200,
    save_frames: bool = True,
    no_progress: bool = False,
) -> int:
    """Replay a saved trace against a saved environment spec."""

    from infenv.runtime import MiniGridRuntime

    resolved = _load_resolved_env_spec(resolved_env_spec)
    save_dir.mkdir(parents=True, exist_ok=True)
    write_text(
        save_dir / "command.txt",
        f"replay --resolved-env-spec {resolved_env_spec} --trace {trace}\n",
    )
    write_json(save_dir / "resolved_env_spec.json", resolved)

    env = MiniGridRuntime(resolved, obs_mode=obs_mode)
    try:
        runner = PolicyRunner(
            env,
            ReplayPolicy(trace),
            max_steps=max_steps,
            save_dir=save_dir,
            save_frames=save_frames,
            show_progress=not no_progress,
        )
        result = runner.run()
    finally:
        env.close()

    print("policy: replay")
    print(f"env: {result['env_id']}")
    print(f"steps: {result['steps']}")
    print(f"trace: {save_dir / 'trace.json'}")
    return 0


@app.command
def batch(
    prompts: Path,
    seeds: Annotated[list[int], Parameter(consume_multiple=True)],
    save_dir: Path,
    policy: BatchPolicyName = "llm",
    llm_provider: Literal["openai", "mock"] = "openai",
    model: str | None = None,
    obs_mode: Literal["text", "symbolic", "rgb", "multimodal"] = "text",
    max_steps: int = 200,
    save_frames: bool = True,
    jobs: int = 1,
    no_progress: bool = False,
) -> int:
    """Run a batch of prompt/seed combinations."""

    from infenv.batch import render_summary_table, run_batch

    model = model or default_planner_model()
    result = run_batch(
        prompts,
        seeds,
        save_dir=save_dir,
        policy_name=policy,
        obs_mode=obs_mode,
        max_steps=max_steps,
        llm_provider=llm_provider,
        model=model,
        save_frames=save_frames,
        jobs=jobs,
        no_progress=no_progress,
    )
    print(render_summary_table(result))
    return 0


@app.command(name="generate-batch")
def generate_batch(
    prompts: Path,
    seeds: Annotated[list[int], Parameter(consume_multiple=True)],
    save_dir: Path,
    llm_provider: Literal["openai", "mock"] = "openai",
    model: str | None = None,
    no_progress: bool = False,
) -> int:
    """Generate a batch of environment specs without running policies."""

    from infenv.generate_batch import run_generate_batch

    model = model or default_planner_model()
    result = run_generate_batch(
        prompts,
        seeds,
        save_dir=save_dir,
        llm_provider=llm_provider,
        model=model,
        no_progress=no_progress,
    )
    print(f"generated batch: {result.output_dir}")
    print(f"prompts: {result.metrics.num_prompts}")
    print(f"runs: {result.metrics.num_runs}")
    print(f"planner success: {result.metrics.planner_success_rate:.2%}")
    print(f"validation success: {result.metrics.validation_success_rate:.2%}")
    print(f"artifact success: {result.metrics.artifact_success_rate:.2%}")
    return 0


@app.command(name="list-templates")
def list_templates_command() -> int:
    """List supported text-level templates."""

    for name in list_templates():
        print(name)
    return 0


@app.command(name="list-envs")
def list_envs_command() -> int:
    """List MiniGrid environment IDs known to the catalog."""

    for env_id in list_env_ids():
        print(env_id)
    return 0


@app.command(name="validate-agent")
def validate_agent_command(
    prompt: str,
    save_dir: Path,
    llm_provider: Literal["openai", "mock"] = "mock",
    max_steps: int = 10,
    no_progress: bool = False,
) -> int:
    """Validate the harness on a small offline or OpenAI-backed smoke run."""

    from infenv.validate_agent import validate_agent_run

    report = validate_agent_run(
        prompt=prompt,
        save_dir=save_dir,
        llm_provider=llm_provider,
        max_steps=max_steps,
        show_progress=not no_progress,
    )
    write_json(save_dir / "validation_report.json", report)

    for check in report.checks:
        status = "passed" if check.passed else "failed"
        print(f"{check.name}: {status} - {check.message}")
    print(f"valid: {report.valid}")
    return 0 if report.valid else 1


def main(argv: list[str] | None = None) -> int:
    """Run the CLI with optional explicit argv."""

    try:
        result = app(argv) if argv is not None else app()
        if isinstance(result, int):
            return result
    except SystemExit as exc:
        if isinstance(exc.code, int):
            return exc.code
        return 0
    return 0


def _plan_task(
    prompt: str,
    *,
    seed: int,
    llm_provider: str,
    planner_model: str | None,
) -> TaskSpec:
    planner_model = planner_model or default_planner_model()
    llm = make_llm_client(llm_provider, planner_model, role="planner")
    planner = make_planner(llm_provider, llm)
    return planner.plan(prompt, seed=seed)


def _normalize_env_prompt(prompt: str) -> str:
    prompt = prompt.strip()
    if prompt.lower().startswith("/generate"):
        prompt = prompt[len("/generate") :].strip()
    if prompt == "":
        raise ValueError("environment prompt cannot be empty")
    return prompt


def _load_resolved_env_spec(
    resolved_env_spec: Path | None,
    *,
    env_id: str | None = None,
) -> ResolvedEnvSpec:
    if resolved_env_spec is not None:
        return ResolvedEnvSpec.model_validate_json(resolved_env_spec.read_text(encoding="utf-8"))
    if env_id is None:
        raise ValueError("run/replay requires --resolved-env-spec or --env-id")
    template = _template_name_for_env_id(env_id)
    task = TaskSpec(
        prompt=env_id,
        mission=env_id,
        template=template,
        env_id=env_id,
        seed=0,
    )
    return ResolvedEnvSpec(
        env_id=env_id,
        kwargs={},
        template=template,
        mission=env_id,
        seed=0,
        task=task,
    )


def _template_name_for_env_id(env_id: str) -> str:
    for template_name, info in TEMPLATE_CATALOG.items():
        if env_id in info.env_ids:
            return template_name
    return "custom"


def _run_command_text(
    *,
    env_id: str | None,
    resolved_env_spec: Path | None,
    policy: str,
    llm_provider: str,
    model: str,
) -> str:
    if resolved_env_spec is not None:
        return (
            f"run --resolved-env-spec {resolved_env_spec} --policy {policy} "
            f"--llm-provider {llm_provider} --model {model}\n"
        )
    return (
        f"run --env-id {env_id} --policy {policy} --llm-provider {llm_provider} "
        f"--model {model}\n"
    )

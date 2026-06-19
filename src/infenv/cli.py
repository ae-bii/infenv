"""Command-line entry points for infenv."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from random import Random

from infenv.agent import solve_scene
from infenv.batch import render_summary_table, run_batch
from infenv.env import InfEnv
from infenv.generator import generate_scene, write_scene_artifacts
from infenv.generators import DeterministicSceneGenerator
from infenv.generators import LLMSceneGenerator
from infenv.generators import LLMSpecSceneGenerator
from infenv.parser import TaskRequest
from infenv.parser import parse_prompt
from infenv.parser import parse_task_request
from infenv.registry import get_template
from infenv.registry import list_templates
from infenv.policies import KeyboardPolicy
from infenv.policies import LLMPolicy
from infenv.policies import Policy
from infenv.policies import RandomPolicy
from infenv.policies import ReplayPolicy
from infenv.policies import ScriptedPolicy
from infenv.policies import VisionPolicyStub
from infenv.repair import generate_with_repair
from infenv.runner import PolicyRunner
from infenv.runner import PolicyRunResult
from infenv.renderer import PlaySessionResult, play_scene
from infenv.schema import SceneSpec
from infenv.validator import validate_scene
from infenv.templates.engine import SUPPORTED_TEMPLATE_NAMES
from infenv.world import Action, World


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(prog="infenv")
    subparsers = parser.add_subparsers(dest="command", required=True)

    parse_parser = subparsers.add_parser("parse", help="Parse a text prompt into a scene request")
    parse_parser.add_argument("--prompt", required=True, help="Input prompt to parse")
    parse_parser.add_argument("--seed", type=int, default=0, help="Seed to attach to the request")
    parse_parser.add_argument(
        "--json", action="store_true", help="Print the parsed request as JSON"
    )

    subparsers.add_parser("list-templates", help="List registered template names")

    generate_parser = subparsers.add_parser("generate", help="Generate a scene spec from a prompt")
    generate_parser.add_argument("--prompt", help="Input prompt to parse")
    generate_parser.add_argument(
        "--template",
        default=None,
        help="Template name to generate directly",
    )
    generate_parser.add_argument("--seed", type=int, default=0, help="Seed for generation")
    generate_parser.add_argument("--difficulty", type=int, default=None, help="Template difficulty")
    generate_parser.add_argument("--width", type=int, default=None, help="Template width")
    generate_parser.add_argument("--height", type=int, default=None, help="Template height")
    generate_parser.add_argument(
        "--json", action="store_true", help="Print the generated spec as JSON"
    )
    generate_parser.add_argument(
        "--render",
        action="store_true",
        help="Write spec.json and preview.png artifacts",
    )
    generate_parser.add_argument(
        "--save-dir",
        type=Path,
        default=None,
        help="Directory for generated artifacts",
    )
    generate_parser.add_argument(
        "--generator",
        choices=["deterministic", "llm", "llm-spec"],
        default=None,
        help="Scene generator backend",
    )
    generate_parser.add_argument(
        "--llm-provider",
        choices=["mock", "openai"],
        default="mock",
        help="LLM provider for llm generator",
    )
    generate_parser.add_argument("--model", default="gpt-5.5", help="LLM model name")
    generate_parser.add_argument(
        "--repair-attempts",
        type=int,
        default=1,
        help="Retry invalid scene specs this many times",
    )

    validate_parser = subparsers.add_parser("validate", help="Validate a generated scene spec")
    validate_parser.add_argument("spec_path", type=Path, help="Path to a scene spec JSON file")
    validate_parser.add_argument(
        "--json", action="store_true", help="Print the validation report as JSON"
    )

    simulate_parser = subparsers.add_parser("simulate", help="Run a step-by-step world simulation")
    simulate_parser.add_argument("--prompt", required=True, help="Input prompt to parse")
    simulate_parser.add_argument("--seed", type=int, default=0, help="Seed for generation")
    simulate_parser.add_argument(
        "--actions",
        required=True,
        help="Comma-separated action sequence, for example right,right,pickup,toggle",
    )

    play_parser = subparsers.add_parser("play", help="Open a playable Pygame window")
    play_parser.add_argument("--prompt", required=True, help="Input prompt to parse")
    play_parser.add_argument("--seed", type=int, default=0, help="Seed for generation")
    play_parser.add_argument(
        "--render", action="store_true", help="Write spec.json and preview.png artifacts"
    )
    play_parser.add_argument(
        "--save-dir", type=Path, default=None, help="Directory for rendered artifacts"
    )
    play_parser.add_argument("--headless", action="store_true", help="Run without a visible window")
    play_parser.add_argument("--max-frames", type=int, default=None, help=argparse.SUPPRESS)

    solve_parser = subparsers.add_parser(
        "solve", help="Solve a generated scene with the symbolic agent"
    )
    solve_parser.add_argument("--prompt", required=True, help="Input prompt to parse")
    solve_parser.add_argument("--seed", type=int, default=0, help="Seed for generation")
    solve_parser.add_argument("--max-steps", type=int, default=500, help="Maximum search depth")
    solve_parser.add_argument("--json", action="store_true", help="Print the solve result as JSON")
    solve_parser.add_argument(
        "--render", action="store_true", help="Write spec.json and preview.png artifacts"
    )
    solve_parser.add_argument(
        "--save-dir", type=Path, default=None, help="Directory for rendered artifacts"
    )

    batch_parser = subparsers.add_parser("batch", help="Run prompt/seed batch evaluation")
    batch_parser.add_argument(
        "--prompts", type=Path, required=True, help="Path to YAML prompt list"
    )
    batch_parser.add_argument("--seeds", type=int, nargs="+", required=True, help="Seed list")
    batch_parser.add_argument(
        "--policy",
        default=None,
        choices=["random", "scripted", "llm", "vision_stub", "vision_policy_stub"],
        help="Optional policy to evaluate",
    )
    batch_parser.add_argument(
        "--obs-mode",
        default="symbolic",
        choices=["symbolic", "local_symbolic", "grid", "rgb", "multimodal"],
        help="Observation mode for policy runs",
    )
    batch_parser.add_argument("--obs-radius", type=int, default=5, help="Local obs radius")
    batch_parser.add_argument(
        "--reward-mode",
        default="sparse",
        choices=["sparse", "dense", "event"],
        help="Reward mode for policy runs",
    )
    batch_parser.add_argument("--max-steps", type=int, default=500, help="Maximum episode length")
    batch_parser.add_argument(
        "--llm-provider",
        choices=["mock", "openai"],
        default="mock",
        help="LLM provider for llm policy",
    )
    batch_parser.add_argument("--model", default="gpt-5.5", help="LLM model name")
    batch_parser.add_argument(
        "--save-frames",
        action="store_true",
        help="Save rendered policy frames",
    )
    batch_parser.add_argument(
        "--save-dir", type=Path, default=None, help="Optional output directory"
    )

    run_parser = subparsers.add_parser("run", help="Run a policy in the standard InfEnv wrapper")
    run_scene_group = run_parser.add_mutually_exclusive_group(required=True)
    run_scene_group.add_argument("--prompt", help="Input prompt to parse")
    run_scene_group.add_argument("--scene", type=Path, help="Path to a saved scene spec")
    run_parser.add_argument("--seed", type=int, default=0, help="Seed for generation")
    run_parser.add_argument("--policy", default="random", help="Policy name to run")
    run_parser.add_argument("--obs-mode", default="symbolic", help="Observation mode")
    run_parser.add_argument("--obs-radius", type=int, default=5, help="Local observation radius")
    run_parser.add_argument("--reward-mode", default="sparse", help="Reward mode")
    run_parser.add_argument("--max-steps", type=int, default=500, help="Maximum episode length")
    run_parser.add_argument("--trace", type=Path, default=None, help="Replay trace path")
    run_parser.add_argument(
        "--llm-provider",
        choices=["mock", "openai"],
        default="mock",
        help="LLM provider for llm policy",
    )
    run_parser.add_argument("--model", default="gpt-5.5", help="LLM model name")
    run_parser.add_argument("--render", action="store_true", help="Save RGB frames")
    run_parser.add_argument("--save-frames", action="store_true", help="Save RGB frames")
    run_parser.add_argument("--save-dir", type=Path, default=None, help="Directory for outputs")
    run_parser.add_argument("--json", action="store_true", help="Print run result as JSON")

    replay_parser = subparsers.add_parser(
        "replay", help="Replay a saved trace against a saved scene"
    )
    replay_parser.add_argument("--scene", type=Path, required=True, help="Path to scene spec")
    replay_parser.add_argument("--trace", type=Path, required=True, help="Path to action trace")
    replay_parser.add_argument("--max-steps", type=int, default=500, help="Maximum episode length")
    replay_parser.add_argument("--render", action="store_true", help="Save RGB frames")
    replay_parser.add_argument("--save-dir", type=Path, default=None, help="Directory for outputs")
    replay_parser.add_argument("--json", action="store_true", help="Print replay result as JSON")

    record_parser = subparsers.add_parser(
        "record", help="Record multiple policy episodes for a generated prompt"
    )
    record_parser.add_argument("--prompt", required=True, help="Input prompt to parse")
    record_parser.add_argument("--seed", type=int, default=0, help="Seed for generation")
    record_parser.add_argument("--policy", default="scripted", help="Policy name to run")
    record_parser.add_argument("--episodes", type=int, default=1, help="Number of episodes")
    record_parser.add_argument("--obs-mode", default="symbolic", help="Observation mode")
    record_parser.add_argument("--obs-radius", type=int, default=5, help="Local observation radius")
    record_parser.add_argument("--reward-mode", default="sparse", help="Reward mode")
    record_parser.add_argument("--max-steps", type=int, default=500, help="Maximum episode length")
    record_parser.add_argument(
        "--llm-provider",
        choices=["mock", "openai"],
        default="mock",
        help="LLM provider for llm policy",
    )
    record_parser.add_argument("--model", default="gpt-5.5", help="LLM model name")
    record_parser.add_argument("--save-frames", action="store_true", help="Save RGB frames")
    record_parser.add_argument(
        "--save-dir", type=Path, required=True, help="Directory for recorded episodes"
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the infenv CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "parse":
        request = parse_prompt(args.prompt, seed=args.seed)
        print(request.model_dump_json(indent=2))
        return 0

    if args.command == "list-templates":
        for template_name in list_templates():
            print(template_name)
        return 0

    if args.command == "generate":
        repair_dir = None
        if args.save_dir is not None:
            repair_dir = args.save_dir / "repairs"
        try:
            scene = _build_generate_scene(args, repair_dir=repair_dir)
        except ValueError as exc:
            parser.error(str(exc))
        spec_path, preview_path = _maybe_write_scene_artifacts(
            scene,
            command="generate",
            render=args.render,
            save_dir=args.save_dir,
        )
        if args.json:
            print(scene.model_dump_json(indent=2))
        print(f"spec: {spec_path}")
        print(f"preview: {preview_path}")
        return 0

    if args.command == "validate":
        spec = SceneSpec.model_validate_json(args.spec_path.read_text(encoding="utf-8"))
        report = validate_scene(spec)
        if args.json:
            print(report.model_dump_json(indent=2))
            return 0 if report.valid else 1
        status = "VALID" if report.valid else "INVALID"
        print(status)
        for check in report.checks:
            outcome = "passed" if check.passed else "failed"
            print(f"{check.name}: {outcome}")
            for message in check.messages:
                print(f"- {message}")
        return 0 if report.valid else 1

    if args.command == "simulate":
        request = parse_prompt(args.prompt, seed=args.seed)
        scene = generate_scene(request)
        world = World(scene)
        actions = [
            Action(action.strip().lower()) for action in args.actions.split(",") if action.strip()
        ]

        print("INITIAL")
        print(world.render_ascii())
        print(world.observe().model_dump_json(indent=2))

        for index, action in enumerate(actions, start=1):
            world.step(action)
            print(f"STEP {index}: {action.value}")
            print(world.render_ascii())
            print(world.observe().model_dump_json(indent=2))

        return 0

    if args.command == "play":
        scene = _build_scene(args.prompt, args.seed)
        spec_path, preview_path = _maybe_write_scene_artifacts(
            scene,
            command="play",
            render=args.render,
            save_dir=args.save_dir,
        )
        session = play_scene(
            scene,
            prompt=args.prompt,
            headless=args.headless,
            max_frames=args.max_frames,
        )
        if args.render:
            print(f"spec: {spec_path}")
            print(f"preview: {preview_path}")
        print(_play_summary(session))
        return 0

    if args.command == "solve":
        scene = _build_scene(args.prompt, args.seed)
        spec_path, preview_path = _maybe_write_scene_artifacts(
            scene,
            command="solve",
            render=args.render,
            save_dir=args.save_dir,
        )
        result = solve_scene(scene, max_steps=args.max_steps)
        if args.json:
            print(result.model_dump_json(indent=2))
        elif result.success:
            print(f"SUCCESS in {result.steps} steps")
            print("Events:")
            for event in result.events:
                print(f"- {event}")
            print("Verifier: passed")
        else:
            print("FAILURE")
            if result.failure_reason is not None:
                print(result.failure_reason)
        if args.render:
            print(f"spec: {spec_path}")
            print(f"preview: {preview_path}")
        return 0 if result.success else 1

    if args.command == "batch":
        result = run_batch(
            args.prompts,
            args.seeds,
            save_dir=args.save_dir,
            policy_name=args.policy,
            obs_mode=args.obs_mode,
            obs_radius=args.obs_radius,
            reward_mode=args.reward_mode,
            max_steps=args.max_steps,
            llm_provider=args.llm_provider,
            model=args.model,
            save_frames=args.save_frames,
        )
        print(render_summary_table(result))
        return 0

    if args.command == "run":
        scene = (
            _load_scene_spec(args.scene)
            if args.scene is not None
            else _build_scene(args.prompt, args.seed)
        )
        try:
            policy = _make_policy(args.policy, args, trace_path=args.trace)
        except ValueError as exc:
            parser.error(str(exc))
        save_frames = args.render or args.save_frames
        save_dir = args.save_dir
        if save_frames and save_dir is None:
            save_dir = Path("outputs/run_demo")
        result = _run_policy_episode(
            scene,
            policy,
            obs_mode=args.obs_mode,
            reward_mode=args.reward_mode,
            obs_radius=args.obs_radius,
            max_steps=args.max_steps,
            save_frames=save_frames,
            save_dir=save_dir,
        )
        if save_dir is not None:
            (save_dir / "scene_spec.json").write_text(
                scene.model_dump_json(indent=2) + "\n",
                encoding="utf-8",
            )
        if args.json:
            print(json.dumps(result, indent=2, default=str))
        else:
            _print_run_result(args.policy, result)
            if save_dir is not None:
                print(f"trace: {save_dir / 'trace.json'}")
        return 0

    if args.command == "replay":
        scene = _load_scene_spec(args.scene)
        save_frames = args.render
        save_dir = args.save_dir
        if save_frames and save_dir is None:
            save_dir = args.trace.parent / "replay"
        result = _run_policy_episode(
            scene,
            ReplayPolicy(args.trace),
            obs_mode="symbolic",
            reward_mode="sparse",
            obs_radius=5,
            max_steps=args.max_steps,
            save_frames=save_frames,
            save_dir=save_dir,
        )
        if args.json:
            print(json.dumps(result, indent=2, default=str))
        else:
            _print_run_result("replay", result)
        return 0

    if args.command == "record":
        save_dir = args.save_dir
        save_dir.mkdir(parents=True, exist_ok=True)
        try:
            policy = _make_policy(args.policy, args, trace_path=getattr(args, "trace", None))
        except ValueError as exc:
            parser.error(str(exc))
        episode_summaries: list[dict[str, object]] = []

        for episode_index in range(args.episodes):
            scene = _build_scene(args.prompt, args.seed + episode_index)
            episode_dir = save_dir / f"episode_{episode_index:04d}"
            episode_dir.mkdir(parents=True, exist_ok=True)
            (episode_dir / "scene_spec.json").write_text(
                scene.model_dump_json(indent=2) + "\n",
                encoding="utf-8",
            )

            result = _run_policy_episode(
                scene,
                policy,
                obs_mode=args.obs_mode,
                reward_mode=args.reward_mode,
                obs_radius=args.obs_radius,
                max_steps=args.max_steps,
                save_frames=args.save_frames,
                save_dir=episode_dir,
            )

            events = list(result["final_info"].get("events", []))
            (episode_dir / "events.json").write_text(
                json.dumps({"events": events}, indent=2, default=str) + "\n",
                encoding="utf-8",
            )

            episode_summary = {
                "episode": episode_index,
                "prompt": args.prompt,
                "seed": args.seed + episode_index,
                "policy": args.policy,
                "success": result["success"],
                "steps": result["steps"],
                "reward": result["trace"][-1]["reward"] if result["trace"] else 0.0,
                "trace_path": str(episode_dir / "trace.json"),
            }
            (episode_dir / "summary.json").write_text(
                json.dumps(episode_summary, indent=2, default=str) + "\n",
                encoding="utf-8",
            )
            episode_summaries.append(episode_summary)

        print(_record_summary(save_dir, episode_summaries))
        return 0

    parser.error(f"unsupported command: {args.command}")
    return 2


def _build_scene(prompt: str, seed: int) -> SceneSpec:
    request = parse_prompt(prompt, seed=seed)
    return generate_scene(request)


def _build_generate_scene(args, *, repair_dir: Path | None) -> SceneSpec:
    if args.template is not None:
        return _generate_from_template_args(args)

    if args.generator is not None:
        if args.prompt is None:
            raise ValueError("generate with --generator requires --prompt")
        return generate_with_repair(
            args.prompt,
            _make_scene_generator(args),
            validate_scene,
            max_attempts=args.repair_attempts,
            save_dir=repair_dir,
        )

    if args.prompt is None:
        parser = build_parser()
        parser.error("generate requires --prompt or --template")

    task_request = parse_task_request(args.prompt, seed=args.seed)
    task_request = _apply_task_request_overrides(task_request, args)
    if task_request.template in SUPPORTED_TEMPLATE_NAMES:
        return _generate_template_scene(task_request, template_name=task_request.template)
    return generate_with_repair(
        args.prompt,
        DeterministicSceneGenerator(seed=args.seed),
        validate_scene,
        max_attempts=args.repair_attempts,
        save_dir=repair_dir,
    )


def _generate_from_template_args(args) -> SceneSpec:
    template_name = args.template.strip().lower()
    if template_name not in SUPPORTED_TEMPLATE_NAMES:
        msg = f"template {template_name!r} is not implemented yet"
        raise ValueError(msg)

    task_request = _build_template_task_request(args, template_name)
    return _generate_template_scene(task_request, template_name=template_name)


def _build_template_task_request(args, template_name: str) -> TaskRequest:
    if args.prompt is not None:
        task_request = parse_task_request(args.prompt, seed=args.seed)
    else:
        task_request = TaskRequest(
            template=template_name,
            width=args.width if args.width is not None else 8,
            height=args.height if args.height is not None else 8,
            difficulty=args.difficulty if args.difficulty is not None else 1,
            seed=args.seed,
            mission=_default_template_mission(template_name),
            colors=[],
            object_types=[],
            num_rooms=None,
            num_objects=None,
            num_distractors=0,
            num_obstacles=0,
            requires_key=False,
            has_locked_door=False,
            has_lava=False,
            has_dynamic_obstacles=False,
            partial_observability=False,
            memory=False,
            goal_expr=None,
        )

    return _apply_task_request_overrides(task_request, args, template_name=template_name)


def _apply_task_request_overrides(
    task_request: TaskRequest,
    args,
    *,
    template_name: str | None = None,
) -> TaskRequest:
    update: dict[str, object] = {}
    if template_name is not None:
        update["template"] = template_name
    if args.difficulty is not None:
        update["difficulty"] = args.difficulty
    if args.width is not None:
        update["width"] = args.width
    if args.height is not None:
        update["height"] = args.height
    if update:
        task_request = task_request.model_copy(update=update)
    return task_request


def _generate_template_scene(
    task_request: TaskRequest, *, template_name: str | None = None
) -> SceneSpec:
    template = template_name or task_request.template
    registered_template = get_template(template)
    if registered_template is None:
        raise ValueError(f"template {template!r} is not registered")
    return registered_template.generate(task_request, Random(task_request.seed))


def _default_template_mission(template_name: str) -> str:
    template = get_template(template_name)
    if template is not None and template.description:
        return template.description
    return f"{template_name} task"


def _make_scene_generator(args):
    if args.generator == "llm":
        return LLMSceneGenerator(provider=args.llm_provider, model=args.model, seed=args.seed)
    if args.generator == "llm-spec":
        return LLMSpecSceneGenerator(provider=args.llm_provider, model=args.model, seed=args.seed)
    return DeterministicSceneGenerator(seed=args.seed)


def _maybe_write_scene_artifacts(
    scene: SceneSpec,
    *,
    command: str,
    render: bool,
    save_dir: Path | None,
) -> tuple[Path, Path]:
    output_dir = save_dir
    if output_dir is None and command == "generate":
        output_dir = Path("outputs/latest")
    if output_dir is None and not render:
        return Path(""), Path("")
    return write_scene_artifacts(scene, output_dir or Path("outputs/latest"))


def _play_summary(session: PlaySessionResult) -> str:
    status = "SUCCESS" if session.success else "DONE"
    return f"{status} after {session.steps} steps"


def _load_scene_spec(scene_path: Path) -> SceneSpec:
    return SceneSpec.model_validate_json(scene_path.read_text(encoding="utf-8"))


def _make_policy(policy_name: str, args, trace_path: Path | None = None) -> Policy:
    if policy_name == "random":
        return RandomPolicy(seed=args.seed)
    if policy_name == "scripted":
        return ScriptedPolicy()
    if policy_name == "keyboard":
        return KeyboardPolicy()
    if policy_name == "llm":
        return LLMPolicy(provider=args.llm_provider, model=args.model)
    if policy_name in {"vision_stub", "vision_policy_stub"}:
        return VisionPolicyStub()
    if policy_name == "replay":
        if trace_path is None:
            msg = "replay policy requires --trace"
            raise ValueError(msg)
        return ReplayPolicy(trace_path)
    msg = f"unsupported policy: {policy_name}"
    raise ValueError(msg)


def _run_policy_episode(
    scene: SceneSpec,
    policy: Policy,
    *,
    obs_mode: str,
    reward_mode: str,
    obs_radius: int,
    max_steps: int,
    save_frames: bool = False,
    save_dir: Path | None = None,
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


def _print_run_result(policy_name: str, result: PolicyRunResult) -> None:
    trace = result["trace"]
    final_reward = trace[-1]["reward"] if trace else 0.0
    final_info = result["final_info"]
    print(f"policy: {policy_name}")
    print(f"terminated: {final_info.get('terminated', False)}")
    print(f"truncated: {final_info.get('truncated', False)}")
    print(f"reward: {final_reward}")
    print(f"steps: {result['steps']}")
    print(f"success: {result['success']}")
    print(f"events: {len(final_info.get('events', []))}")


def _record_summary(save_dir: Path, episode_summaries: list[dict[str, object]]) -> str:
    success_count = sum(1 for episode in episode_summaries if episode["success"])
    total = len(episode_summaries)
    return "\n".join(
        [
            "Record complete.",
            f"Output dir: {save_dir}",
            f"Episodes: {total}",
            f"Successes: {success_count}",
        ]
    )

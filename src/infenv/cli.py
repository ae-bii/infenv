"""Command-line entry points for infenv."""

from __future__ import annotations

import argparse
from random import Random
from pathlib import Path

from infenv.agent import solve_scene
from infenv.batch import render_summary_table, run_batch
from infenv.env import InfEnv
from infenv.generator import generate_scene, write_scene_artifacts
from infenv.parser import parse_prompt
from infenv.renderer import PlaySessionResult, play_scene
from infenv.schema import SceneSpec
from infenv.validator import validate_scene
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

    generate_parser = subparsers.add_parser("generate", help="Generate a scene spec from a prompt")
    generate_parser.add_argument("--prompt", required=True, help="Input prompt to parse")
    generate_parser.add_argument("--seed", type=int, default=0, help="Seed for generation")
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
        "--save-dir", type=Path, default=None, help="Optional output directory"
    )

    run_parser = subparsers.add_parser("run", help="Run a policy in the standard InfEnv wrapper")
    run_parser.add_argument("--prompt", required=True, help="Input prompt to parse")
    run_parser.add_argument("--seed", type=int, default=0, help="Seed for generation")
    run_parser.add_argument("--policy", default="random", help="Policy name to run")
    run_parser.add_argument("--obs-mode", default="symbolic", help="Observation mode")
    run_parser.add_argument("--obs-radius", type=int, default=5, help="Local observation radius")
    run_parser.add_argument("--reward-mode", default="sparse", help="Reward mode")
    run_parser.add_argument("--max-steps", type=int, default=500, help="Maximum episode length")

    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the infenv CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "parse":
        request = parse_prompt(args.prompt, seed=args.seed)
        print(request.model_dump_json(indent=2))
        return 0

    if args.command == "generate":
        scene = _build_scene(args.prompt, args.seed)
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
        result = run_batch(args.prompts, args.seeds, save_dir=args.save_dir)
        print(render_summary_table(result))
        return 0

    if args.command == "run":
        scene = _build_scene(args.prompt, args.seed)
        env = InfEnv(
            scene,
            obs_mode=args.obs_mode,
            reward_mode=args.reward_mode,
            max_steps=args.max_steps,
            obs_radius=args.obs_radius,
        )
        observation, info = env.reset(seed=args.seed)
        terminated = False
        truncated = False
        reward = 0.0
        rng = Random(args.seed)

        if args.policy != "random":
            parser.error(f"unsupported policy: {args.policy}")

        actions = list(Action)
        while not terminated and not truncated:
            action = rng.choice(actions)
            observation, reward, terminated, truncated, info = env.step(action)

        print(f"policy: {args.policy}")
        print(f"terminated: {terminated}")
        print(f"truncated: {truncated}")
        print(f"reward: {reward}")
        print(f"steps: {info['step_count']}")
        print(f"success: {info['success']}")
        print(f"events: {len(info['events'])}")
        _ = observation
        env.close()
        return 0

    parser.error(f"unsupported command: {args.command}")
    return 2


def _build_scene(prompt: str, seed: int) -> SceneSpec:
    request = parse_prompt(prompt, seed=seed)
    return generate_scene(request)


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

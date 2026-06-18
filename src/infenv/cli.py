"""Command-line entry points for infenv."""

from __future__ import annotations

import argparse
from pathlib import Path

from infenv.generator import generate_scene, write_scene_artifacts
from infenv.parser import parse_prompt
from infenv.schema import SceneSpec
from infenv.validator import validate_scene


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(prog="infenv")
    subparsers = parser.add_subparsers(dest="command", required=True)

    parse_parser = subparsers.add_parser("parse", help="Parse a text prompt into a scene request")
    parse_parser.add_argument("--prompt", required=True, help="Input prompt to parse")
    parse_parser.add_argument("--seed", type=int, default=0, help="Seed to attach to the request")

    generate_parser = subparsers.add_parser("generate", help="Generate a scene spec from a prompt")
    generate_parser.add_argument("--prompt", required=True, help="Input prompt to parse")
    generate_parser.add_argument("--seed", type=int, default=0, help="Seed for generation")

    validate_parser = subparsers.add_parser("validate", help="Validate a generated scene spec")
    validate_parser.add_argument("spec_path", type=Path, help="Path to a scene spec JSON file")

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
        request = parse_prompt(args.prompt, seed=args.seed)
        scene = generate_scene(request)
        spec_path, preview_path = write_scene_artifacts(scene)
        print(f"spec: {spec_path}")
        print(f"preview: {preview_path}")
        return 0

    if args.command == "validate":
        spec = SceneSpec.model_validate_json(args.spec_path.read_text(encoding="utf-8"))
        report = validate_scene(spec)
        status = "VALID" if report.valid else "INVALID"
        print(status)
        for check in report.checks:
            outcome = "passed" if check.passed else "failed"
            print(f"{check.name}: {outcome}")
            for message in check.messages:
                print(f"- {message}")
        return 0 if report.valid else 1

    parser.error(f"unsupported command: {args.command}")
    return 2

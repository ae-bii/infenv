"""Standalone SB3 training demo for prompt-defined InfEnv environments."""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path

import gymnasium as gym

from infenv.artifacts import write_json
from infenv.artifacts import write_text
from infenv.llm import default_planner_model
from infenv.rl import SeedFamilyImageEnv
from infenv.rl import compile_seed_family
from infenv.rl import evaluate_model


def run_training_demo(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--timesteps", type=int, default=50_000)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--save-dir", type=Path, required=True)
    parser.add_argument("--llm-provider", choices=["openai", "mock"], default="mock")
    parser.add_argument("--planner-model")
    args = parser.parse_args(argv)

    args.save_dir.mkdir(parents=True, exist_ok=True)
    planner_model = args.planner_model or default_planner_model()
    write_text(
        args.save_dir / "command.txt",
        " ".join(["sb3_train_demo", *map(str, argv or [])]) + "\n",
    )

    specs = compile_seed_family(
        prompt=args.prompt,
        seeds=args.seeds,
        llm_provider=args.llm_provider,
        planner_model=planner_model,
        save_dir=args.save_dir,
    )
    templates = sorted({spec.template for spec in specs})
    if len(templates) != 1:
        raise ValueError(f"incompatible compiled templates across seeds: {templates}")

    try:
        ppo_cls = importlib.import_module("stable_baselines3").PPO
        dummy_vec_env_cls = importlib.import_module("stable_baselines3.common.vec_env").DummyVecEnv
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise RuntimeError(
            "stable-baselines3 is missing. Run: uv sync --extra rl or uv run --extra rl ..."
        ) from exc

    env = dummy_vec_env_cls([lambda: gym.wrappers.FlattenObservation(SeedFamilyImageEnv(specs))])
    try:
        model = ppo_cls("MlpPolicy", env, verbose=1)
        model.learn(total_timesteps=args.timesteps)
        model_path = args.save_dir / "model"
        model.save(model_path)
    finally:
        env.close()

    metrics = evaluate_model(model, specs, episodes=args.eval_episodes)
    summary = {
        "prompt": args.prompt,
        "seeds": list(args.seeds),
        "timesteps": args.timesteps,
        "llm_provider": args.llm_provider,
        "planner_model": planner_model,
        "templates": templates,
        "env_ids": [spec.env_id for spec in specs],
        "evaluation": metrics,
        "model_path": str(args.save_dir / "model.zip"),
    }
    write_json(args.save_dir / "summary.json", summary)
    write_text(
        args.save_dir / "summary.md",
        "\n".join(
            [
                "# SB3 Demo Summary",
                "",
                f"- prompt: {args.prompt}",
                f"- seeds: {', '.join(str(seed) for seed in args.seeds)}",
                f"- timesteps: {args.timesteps}",
                f"- template: {templates[0]}",
                f"- avg_reward: {metrics['avg_reward']:.3f}",
                f"- success_rate: {metrics['success_rate']:.3f}",
                f"- model_path: {args.save_dir / 'model.zip'}",
                "",
            ]
        ),
    )

    print(f"compiled specs: {args.save_dir / 'compiled_specs'}")
    print(f"templates: {', '.join(templates)}")
    print(f"model: {args.save_dir / 'model.zip'}")
    print(f"summary: {args.save_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_training_demo())

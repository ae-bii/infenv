"""Run a trained SB3 model against an InfEnv environment spec."""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
from typing import Any

from infenv.artifacts import write_json
from infenv.artifacts import write_text
from infenv.llm import default_planner_model
from infenv.live_viewer import PygameFrameViewer
from infenv.rl import compile_seed_family
from infenv.rl import extract_image_observation
from infenv.runner import PolicyRunner
from infenv.runtime import MiniGridRuntime
from infenv.specs import ResolvedEnvSpec


class SB3RolloutPolicy:
    """Thin rollout adapter for a trained SB3 checkpoint."""

    def __init__(self, model_path: Path):
        self.model_path = Path(model_path)
        try:
            ppo_cls = importlib.import_module("stable_baselines3").PPO
        except ModuleNotFoundError as exc:  # pragma: no cover
            raise RuntimeError(
                "stable-baselines3 is missing. Run: uv sync --extra rl or uv run --extra rl ..."
            ) from exc
        self._model = ppo_cls.load(str(self.model_path))
        self.last_reason = f"sb3 rollout {self.model_path.name}"

    def reset(self, task: dict[str, Any]) -> None:
        del task

    def act(self, obs: Any, info: dict[str, Any] | None = None) -> int:
        del info
        image = extract_image_observation(obs)
        action, _ = self._model.predict(image.reshape(-1), deterministic=True)
        return int(action)


def run_rollout(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolved-env-spec", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--llm-provider", choices=["openai", "mock"], default="mock")
    parser.add_argument("--planner-model")
    parser.add_argument("--sb3-model", type=Path, required=True)
    parser.add_argument("--save-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--render-live", action="store_true")
    parser.add_argument("--save-frames", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args(argv)

    if args.resolved_env_spec is None and args.prompt is None:
        raise ValueError("provide --resolved-env-spec or --prompt")
    if args.resolved_env_spec is not None and args.prompt is not None:
        raise ValueError("provide only one of --resolved-env-spec or --prompt")

    args.save_dir.mkdir(parents=True, exist_ok=True)
    write_text(
        args.save_dir / "command.txt",
        " ".join(["run_sb3_rollout.py", *map(str, argv or [])]) + "\n",
    )

    resolved = _load_resolved_spec(
        resolved_env_spec=args.resolved_env_spec,
        prompt=args.prompt,
        seed=args.seed,
        llm_provider=args.llm_provider,
        planner_model=args.planner_model or default_planner_model(),
        save_dir=args.save_dir,
    )
    write_json(args.save_dir / "resolved_env_spec.json", resolved)

    env = MiniGridRuntime(resolved, obs_mode="symbolic")
    viewer = PygameFrameViewer(window_title="InfEnv SB3 Rollout") if args.render_live else None
    try:
        result = PolicyRunner(
            env,
            SB3RolloutPolicy(args.sb3_model),
            max_steps=args.max_steps,
            save_dir=args.save_dir,
            save_frames=args.save_frames,
            show_progress=not args.no_progress,
            frame_callback=viewer.show if viewer is not None else None,
        ).run()
    finally:
        if viewer is not None:
            viewer.close()
        env.close()

    print(f"policy: sb3-rollout")
    print(f"env: {result['env_id']}")
    print(f"steps: {result['steps']}")
    print(f"trace: {args.save_dir / 'trace.json'}")
    return 0


def _load_resolved_spec(
    *,
    resolved_env_spec: Path | None,
    prompt: str | None,
    seed: int,
    llm_provider: str,
    planner_model: str,
    save_dir: Path,
) -> ResolvedEnvSpec:
    if resolved_env_spec is not None:
        return ResolvedEnvSpec.model_validate_json(resolved_env_spec.read_text(encoding="utf-8"))
    specs = compile_seed_family(
        prompt=prompt or "",
        seeds=[seed],
        llm_provider=llm_provider,
        planner_model=planner_model,
        save_dir=save_dir,
    )
    return specs[0]


if __name__ == "__main__":
    raise SystemExit(run_rollout())

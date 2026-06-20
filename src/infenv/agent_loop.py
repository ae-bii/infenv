"""LLM-first agent harness."""

from __future__ import annotations

from pathlib import Path

from infenv.artifacts import write_json, write_text
from infenv.compiler import compile_task
from infenv.llm import StructuredOutputError
from infenv.llm import make_llm_client
from infenv.llm import write_structured_output_artifacts
from infenv.planner import make_planner
from infenv.policies.llm_navigator import LLMNavigatorPolicy
from infenv.policies.mock_navigator import MockNavigatorPolicy
from infenv.progress import spinner
from infenv.progress import status
from infenv.runner import PolicyRunner
from infenv.runtime import MiniGridRuntime
from infenv.specs import AgentRunConfig


class AgentHarness:
    """Run planner -> compile -> environment -> navigator -> artifacts."""

    def run(self, config: AgentRunConfig, *, save_dir: Path) -> dict:
        save_dir.mkdir(parents=True, exist_ok=True)
        write_text(save_dir / "command.txt", config.prompt + "\n")

        planner_llm = make_llm_client(config.llm_provider, config.planner_model)
        planner = make_planner(config.llm_provider, planner_llm)

        status(
            f"planning prompt with model={config.planner_model} via "
            f"{_client_label(config.llm_provider)}",
            disable=not config.show_progress,
        )
        try:
            with spinner("waiting for planner response", disable=not config.show_progress):
                task = planner.plan(config.prompt, seed=config.seed)
        except StructuredOutputError as exc:
            status(
                f"planner failed after retries: {exc}",
                disable=not config.show_progress,
            )
            write_structured_output_artifacts(save_dir, prefix="planner", error=exc)
            raise
        status(
            f"compiled task -> template={task.template}",
            disable=not config.show_progress,
        )
        resolved = compile_task(task)
        write_json(save_dir / "task_spec.json", task)
        write_json(save_dir / "resolved_env_spec.json", resolved)

        env = MiniGridRuntime(resolved, obs_mode=config.obs_mode)
        try:
            status(
                f"navigating {resolved.env_id} for up to {config.max_steps} steps",
                disable=not config.show_progress,
            )
            if config.llm_provider == "mock":
                policy = MockNavigatorPolicy()
            else:
                navigator_llm = make_llm_client(config.llm_provider, config.navigator_model)
                policy = LLMNavigatorPolicy(navigator_llm)

            runner = PolicyRunner(
                env,
                policy,
                max_steps=config.max_steps,
                save_dir=save_dir,
                save_frames=config.save_frames,
                show_progress=config.show_progress,
            )
            result = runner.run()
        finally:
            env.close()

        status(
            f"finished agent run: steps={result['steps']} reward={result['total_reward']:.2f}",
            disable=not config.show_progress,
        )
        return {
            "task": task.model_dump(mode="json"),
            "resolved": resolved.model_dump(mode="json"),
            "run": result,
        }


def _client_label(provider: str) -> str:
    if provider == "mock":
        return "mock client"
    return "OpenAI-compatible client"

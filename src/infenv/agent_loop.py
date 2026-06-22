"""LLM-first agent harness."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from typing import Callable

from infenv.artifacts import write_json, write_list_markdown, write_text
from infenv.compiler import compile_task
from infenv.llm import StructuredOutputError
from infenv.llm import make_llm_client
from infenv.llm import openai_timeout_seconds_for_role
from infenv.llm import planner_max_attempts
from infenv.llm import write_structured_output_artifacts
from infenv.planner import make_planner
from infenv.policies.llm_navigator import NAVIGATOR_PROMPT_TIERS
from infenv.policies.llm_navigator import LLMNavigatorPolicy
from infenv.policies.mock_navigator import MockNavigatorPolicy
from infenv.progress import spinner
from infenv.progress import status
from infenv.runner import PolicyRunner
from infenv.runtime import MiniGridRuntime
from infenv.specs import AgentRunConfig


class AgentHarness:
    """Run planner -> compile -> environment -> navigator -> artifacts."""

    def run(
        self,
        config: AgentRunConfig,
        *,
        save_dir: Path,
        event_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict:
        save_dir.mkdir(parents=True, exist_ok=True)
        write_text(save_dir / "command.txt", config.prompt + "\n")

        planner_llm = make_llm_client(config.llm_provider, config.planner_model, role="planner")
        planner = make_planner(config.llm_provider, planner_llm)

        planner_status = (
            f"planning prompt with model={config.planner_model} via "
            f"{_client_label(config.llm_provider)}"
        )
        if config.llm_provider == "openai":
            planner_status += (
                f" (timeout={openai_timeout_seconds_for_role('planner'):.0f}s, "
                f"attempts={planner_max_attempts()})"
            )
        _emit_event(
            event_callback,
            {
                "type": "planner_started",
                "model": config.planner_model,
                "provider": config.llm_provider,
            },
        )
        status(planner_status, disable=not config.show_progress)
        try:
            with spinner(
                f"waiting for planner response (max {planner_max_attempts()} attempts)",
                disable=not config.show_progress,
            ):
                task = planner.plan(config.prompt, seed=config.seed)
        except StructuredOutputError as exc:
            _emit_event(
                event_callback,
                {
                    "type": "planner_failed",
                    "error": str(exc),
                    "model": config.planner_model,
                },
            )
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
        _emit_event(
            event_callback,
            {
                "type": "planner_finished",
                "template": task.template,
                "env_id": resolved.env_id,
                "features": list(task.features),
            },
        )
        write_json(save_dir / "task_spec.json", task)
        write_json(save_dir / "resolved_env_spec.json", resolved)
        write_json(save_dir / "planner_plan.json", _planner_plan_payload(task, resolved.env_id))
        write_list_markdown(
            save_dir / "planner_plan.md",
            title="InfEnv Planner Plan",
            lines=_planner_plan_markdown_lines(task, resolved.env_id),
        )

        env = MiniGridRuntime(resolved, obs_mode=config.obs_mode)
        try:
            _emit_event(
                event_callback,
                {
                    "type": "navigator_started",
                    "env_id": resolved.env_id,
                    "template": resolved.template,
                    "max_steps": config.max_steps,
                },
            )
            status(
                f"navigating {resolved.env_id} for up to {config.max_steps} steps",
                disable=not config.show_progress,
            )
            if config.llm_provider == "mock":
                policy = MockNavigatorPolicy()
            else:
                status(
                    (
                        f"navigator model={config.navigator_model} via {_client_label(config.llm_provider)} "
                        f"(timeout={openai_timeout_seconds_for_role('navigator'):.0f}s, "
                        f"prompt_tiers={len(NAVIGATOR_PROMPT_TIERS)})"
                    ),
                    disable=not config.show_progress,
                )
                navigator_llm = make_llm_client(
                    config.llm_provider,
                    config.navigator_model,
                    role="navigator",
                )
                policy = LLMNavigatorPolicy(navigator_llm)

            runner = PolicyRunner(
                env,
                policy,
                max_steps=config.max_steps,
                save_dir=save_dir,
                save_frames=config.save_frames,
                show_progress=config.show_progress,
                event_callback=event_callback,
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


def _emit_event(
    callback: Callable[[dict[str, Any]], None] | None,
    event: dict[str, Any],
) -> None:
    if callback is None:
        return
    callback(event)


def _client_label(provider: str) -> str:
    if provider == "mock":
        return "mock client"
    return "OpenAI-compatible client"


def _planner_plan_payload(task, env_id: str | None) -> dict:
    goal = task.goal.model_dump(mode="json") if task.goal is not None else None
    return {
        "prompt": task.prompt,
        "mission": task.mission,
        "template": task.template,
        "env_id": env_id,
        "backend": task.backend,
        "seed": task.seed,
        "difficulty": task.difficulty,
        "size": task.size,
        "requires_navigation": task.requires_navigation,
        "use_custom_layout": task.use_custom_layout,
        "colors": list(task.colors),
        "object_types": list(task.object_types),
        "features": list(task.features),
        "goal": goal,
    }


def _planner_plan_markdown_lines(task, env_id: str | None) -> list[str]:
    goal_text = ""
    if task.goal is not None:
        goal_text = task.goal.text or task.goal.kind
    return [
        f"- **prompt**: {task.prompt}",
        f"- **mission**: {task.mission}",
        f"- **template**: {task.template}",
        f"- **env_id**: {env_id}",
        f"- **backend**: {task.backend}",
        f"- **seed**: {task.seed}",
        f"- **difficulty**: {task.difficulty}",
        f"- **size**: {task.size}",
        f"- **requires_navigation**: {task.requires_navigation}",
        f"- **colors**: {', '.join(task.colors) if task.colors else 'none'}",
        f"- **object_types**: {', '.join(task.object_types) if task.object_types else 'none'}",
        f"- **features**: {', '.join(task.features) if task.features else 'none'}",
        f"- **goal**: {goal_text or 'none'}",
    ]

"""LLM-backed environment planner."""

from __future__ import annotations

from infenv.llm import LLMClient
from infenv.llm import complete_structured_output
from infenv.specs import TaskSpec


PLANNER_SYSTEM_PROMPT = """
You are an environment-construction agent.

Your job is to convert a user text command into TaskSpec JSON for a MiniGrid-backed environment
harness.

The environment must be playable in 2D.

Choose one template:
empty, door_key, unlock, unlock_pickup, blocked_unlock_pickup, key_corridor,
locked_room, four_rooms, multi_room, goto_object, goto_door, fetch, put_near,
red_blue_door, lava_gap, crossing, dynamic_obstacles, memory, playground.

You may set env_id directly if the user clearly requests a specific MiniGrid environment.

Prefer stock MiniGrid environments when possible.
Set use_custom_layout=false unless no stock MiniGrid template can reasonably express the command.

Set requires_navigation=true unless the user only asks to generate the scene.

Return only JSON matching TaskSpec.
Do not include markdown.
Do not invent unsupported backend names.
""".strip()


class LLMEnvironmentPlanner:
    """Planner that delegates to a real LLM client."""

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def plan(self, prompt: str, *, seed: int = 0) -> TaskSpec:
        task = complete_structured_output(
            self.llm,
            component="planner",
            expected_type="TaskSpec",
            system=PLANNER_SYSTEM_PROMPT,
            prompt=f"seed={seed}\ncommand={prompt}",
            schema=TaskSpec.model_json_schema(),
            validator=TaskSpec.model_validate,
        )
        return _normalize_task(task, prompt=prompt, seed=seed)


class MockEnvironmentPlanner:
    """Planner used for offline smoke tests and deterministic demos."""

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def plan(self, prompt: str, *, seed: int = 0) -> TaskSpec:
        task = complete_structured_output(
            self.llm,
            component="planner",
            expected_type="TaskSpec",
            system=PLANNER_SYSTEM_PROMPT,
            prompt=f"seed={seed}\ncommand={prompt}",
            schema=TaskSpec.model_json_schema(),
            validator=TaskSpec.model_validate,
        )
        return _normalize_task(task, prompt=prompt, seed=seed, force_mission=True)


def make_planner(provider: str, llm: LLMClient):
    """Return the appropriate planner implementation for the provider."""

    if provider == "mock":
        return MockEnvironmentPlanner(llm)
    return LLMEnvironmentPlanner(llm)


def _normalize_task(
    task: TaskSpec,
    *,
    prompt: str,
    seed: int,
    force_mission: bool = False,
) -> TaskSpec:
    mission = prompt if force_mission or not task.mission else task.mission
    return task.model_copy(update={"prompt": prompt, "mission": mission, "seed": seed})

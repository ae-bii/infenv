from __future__ import annotations

from infenv.specs import AgentRunConfig, GoalSpec, ResolvedEnvSpec, TaskSpec


def test_specs_round_trip() -> None:
    goal = GoalSpec(kind="freeform", text="reach the goal")
    task = TaskSpec(
        prompt="make an empty room",
        mission="make an empty room",
        template="empty",
        goal=goal,
        size=8,
    )
    resolved = ResolvedEnvSpec(
        env_id="MiniGrid-Empty-8x8-v0",
        kwargs={},
        template="empty",
        mission="make an empty room",
        seed=7,
        task=task,
    )
    config = AgentRunConfig(prompt="make an empty room")

    assert TaskSpec.model_validate(task.model_dump()).template == "empty"
    assert ResolvedEnvSpec.model_validate(resolved.model_dump()).env_id == "MiniGrid-Empty-8x8-v0"
    assert config.llm_provider == "openai"

from __future__ import annotations

from infenv.llm import MockLLMClient
from infenv.planner import LLMEnvironmentPlanner, MockEnvironmentPlanner, make_planner


def test_mock_environment_planner_is_deterministic() -> None:
    planner = MockEnvironmentPlanner(MockLLMClient())
    task = planner.plan("Create a dynamic obstacles environment.", seed=11)

    assert task.template == "dynamic_obstacles"
    assert task.seed == 11
    assert task.mission == "Create a dynamic obstacles environment."


def test_make_planner_selects_mock_backend() -> None:
    planner = make_planner("mock", MockLLMClient())

    assert isinstance(planner, MockEnvironmentPlanner)


def test_llm_and_mock_planners_share_schema() -> None:
    planner = LLMEnvironmentPlanner(MockLLMClient())
    task = planner.plan("Create a lava crossing environment.", seed=5)

    assert task.template == "crossing"
    assert task.size == 9

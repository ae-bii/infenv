from __future__ import annotations

from infenv.llm import MockLLMClient
from infenv.llm import StructuredOutputError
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


def test_mock_environment_planner_preserves_explicit_dimensions() -> None:
    planner = MockEnvironmentPlanner(MockLLMClient())
    task = planner.plan("Create a 9x9 room with a door and key.", seed=7)

    assert task.template == "door_key"
    assert task.features == ["door_key"]
    assert task.size == 9
    assert task.width == 9
    assert task.height == 9


def test_planner_salvage_does_not_override_obstructed_maze_template() -> None:
    planner = LLMEnvironmentPlanner(MisleadingPlannerLLM())

    task = planner.plan("Make an obstructed maze", seed=3)

    assert task.template == "custom"
    assert task.use_custom_layout is True


def test_mock_environment_planner_infers_put_near_from_natural_phrasing() -> None:
    planner = MockEnvironmentPlanner(MockLLMClient())

    task = planner.plan(
        "Create a task where the agent must put one object near another object.", seed=4
    )

    assert task.template == "put_near"
    assert task.goal is not None
    assert task.goal.kind == "put_near"


def test_mock_environment_planner_infers_put_near_from_next_to_phrasing() -> None:
    planner = MockEnvironmentPlanner(MockLLMClient())

    task = planner.plan(
        "Create a task where the agent should place one item next to another.", seed=4
    )

    assert task.template == "put_near"
    assert task.goal is not None
    assert task.goal.kind == "put_near"


def test_mock_environment_planner_keeps_goto_and_fetch_natural_phrasing() -> None:
    planner = MockEnvironmentPlanner(MockLLMClient())

    goto_object = planner.plan("Create a scene where the agent must approach the object.", seed=1)
    goto_door = planner.plan("Create a scene where the agent must approach the door.", seed=1)
    fetch = planner.plan(
        "Create a room with several objects. The agent should pick up the requested item.", seed=1
    )

    assert goto_object.template == "goto_object"
    assert goto_door.template == "goto_door"
    assert fetch.template == "fetch"


class ProsePlannerLLM:
    def complete_json_raw(self, *, system: str, prompt: str, schema: dict[str, object]) -> str:
        del system, prompt, schema
        return (
            'We\'ll create a MiniGrid-style "DoorKey" task with seed 0, containing a '
            "locked red door, a red key, and a goal behind the door."
        )

    def complete_json(
        self, *, system: str, prompt: str, schema: dict[str, object]
    ) -> dict[str, object]:
        del system, prompt, schema
        raise AssertionError("complete_json should not be called directly")

    def complete_text(self, *, system: str, prompt: str) -> str:
        del system, prompt
        raise AssertionError("planner salvage should avoid a remote repair call")


class TimeoutPlannerLLM:
    def __init__(self) -> None:
        self.calls = 0

    def complete_json_raw(self, *, system: str, prompt: str, schema: dict[str, object]) -> str:
        del system, prompt, schema
        self.calls += 1
        raise TimeoutError("Request timed out")

    def complete_json(
        self, *, system: str, prompt: str, schema: dict[str, object]
    ) -> dict[str, object]:
        del system, prompt, schema
        raise AssertionError("complete_json should not be called directly")

    def complete_text(self, *, system: str, prompt: str) -> str:
        del system, prompt
        raise AssertionError("timeout retries should repeat schema mode, not repair mode")


class CapturingPlannerLLM:
    def __init__(self) -> None:
        self.system = ""
        self.prompt = ""

    def complete_json_raw(self, *, system: str, prompt: str, schema: dict[str, object]) -> str:
        del schema
        self.system = system
        self.prompt = prompt
        return """
{
  "prompt": "Make an obstructed maze",
  "mission": "Make an obstructed maze",
  "backend": "minigrid",
  "template": "custom",
  "env_id": null,
  "seed": 3,
  "difficulty": 1,
  "size": 9,
  "width": null,
  "height": null,
  "num_rooms": null,
  "num_objects": null,
  "num_distractors": 0,
  "num_obstacles": 0,
  "colors": [],
  "object_types": [],
  "goal": {"kind": "freeform", "text": "Make an obstructed maze"},
  "requires_navigation": true,
  "use_custom_layout": true,
  "custom_layout_hint": "Make an obstructed maze"
}
"""

    def complete_json(
        self, *, system: str, prompt: str, schema: dict[str, object]
    ) -> dict[str, object]:
        del system, prompt, schema
        raise AssertionError("complete_json should not be called directly")

    def complete_text(self, *, system: str, prompt: str) -> str:
        del system, prompt
        raise AssertionError("repair should not be called")


class MisleadingPlannerLLM:
    def complete_json_raw(self, *, system: str, prompt: str, schema: dict[str, object]) -> str:
        del system, prompt, schema
        return "This is actually a lava crossing task."

    def complete_json(
        self, *, system: str, prompt: str, schema: dict[str, object]
    ) -> dict[str, object]:
        del system, prompt, schema
        raise AssertionError("complete_json should not be called directly")

    def complete_text(self, *, system: str, prompt: str) -> str:
        del system, prompt
        raise AssertionError("planner salvage should not need repair here")


class EmptyTemplatePlannerLLM:
    def complete_json_raw(self, *, system: str, prompt: str, schema: dict[str, object]) -> str:
        del system, prompt, schema
        return """
{
  "prompt": "Create a room with several objects. Pick up the target object.",
  "mission": "Pick up the target object.",
  "backend": "minigrid",
  "template": "empty",
  "env_id": null,
  "seed": 0,
  "difficulty": 1,
  "size": 8,
  "width": 8,
  "height": 8,
  "num_rooms": 1,
  "num_objects": 5,
  "num_distractors": 4,
  "num_obstacles": 0,
  "colors": [],
  "object_types": [],
  "features": ["fetch"],
  "goal": {"kind": "freeform", "text": "Pick up the target object."},
  "requires_navigation": true,
  "use_custom_layout": false,
  "custom_layout_hint": null
}
"""

    def complete_json(
        self, *, system: str, prompt: str, schema: dict[str, object]
    ) -> dict[str, object]:
        del system, prompt, schema
        raise AssertionError("complete_json should not be called directly")

    def complete_text(self, *, system: str, prompt: str) -> str:
        del system, prompt
        raise AssertionError("repair should not be called")


def test_planner_salvages_common_stock_task_from_prose_response() -> None:
    planner = LLMEnvironmentPlanner(ProsePlannerLLM())

    task = planner.plan(
        "make a door key task with a locked red door, a red key, and a goal behind the door",
        seed=7,
    )

    assert task.template == "door_key"
    assert task.seed == 7
    assert task.colors == ["red"]
    assert "key" in task.object_types


def test_planner_prompt_is_strict_json_contract() -> None:
    llm = CapturingPlannerLLM()
    planner = LLMEnvironmentPlanner(llm)

    task = planner.plan("Make an obstructed maze", seed=3)

    assert task.template == "custom"
    assert "The first character of your response must be" in llm.system
    assert "Do not include sample layouts" in llm.system
    assert "Return a JSON object with this shape" in llm.prompt
    assert '"template": "<one supported template>"' in llm.prompt
    assert "Do not answer conversationally" in llm.prompt


def test_planner_timeout_retries_schema_before_failing_for_unknown_prompt(monkeypatch) -> None:
    monkeypatch.setenv("INFENV_PLANNER_MAX_ATTEMPTS", "2")
    planner_llm = TimeoutPlannerLLM()
    planner = LLMEnvironmentPlanner(planner_llm)

    try:
        planner.plan("invent a brand new topology that matches no stock template", seed=0)
    except StructuredOutputError as exc:
        assert planner_llm.calls == 2
        assert [attempt.mode for attempt in exc.attempts] == ["schema", "retry_schema"]
    else:
        raise AssertionError("expected StructuredOutputError")


def test_planner_timeout_salvages_known_prompt_without_raw_response() -> None:
    planner = LLMEnvironmentPlanner(TimeoutPlannerLLM())

    task = planner.plan("Make an obstructed maze.", seed=3)

    assert task.template == "custom"
    assert task.seed == 3


def test_planner_maps_obstructed_maze_to_custom_scene() -> None:
    planner = MockEnvironmentPlanner(MockLLMClient())

    task = planner.plan("Make an obstructed maze.", seed=3)

    assert task.template == "custom"
    assert task.use_custom_layout is True
    assert task.prompt == "Make an obstructed maze."
    assert task.goal is not None
    assert task.goal.text == "Make an obstructed maze."


def test_planner_maps_locked_door_maze_to_custom_scene() -> None:
    planner = MockEnvironmentPlanner(MockLLMClient())

    task = planner.plan("generate an environment with a maze and locked doors with keys", seed=4)

    assert task.template == "custom"
    assert task.features == ["door_key", "maze"]
    assert task.use_custom_layout is True
    assert task.seed == 4


def test_planner_maps_multiple_objects_prompt_to_fetch() -> None:
    planner = MockEnvironmentPlanner(MockLLMClient())

    task = planner.plan(
        "generate an env with multiple objects and the task is to choose the correct one",
        seed=8,
    )

    assert task.template == "fetch"


def test_planner_maps_requested_item_prompt_to_fetch() -> None:
    planner = MockEnvironmentPlanner(MockLLMClient())

    task = planner.plan("Create a room where the agent picks up the requested item.", seed=3)

    assert task.template == "fetch"


def test_planner_rewrites_empty_template_when_prompt_implies_fetch() -> None:
    planner = LLMEnvironmentPlanner(EmptyTemplatePlannerLLM())

    task = planner.plan("Create a room with several objects. Pick up the target object.", seed=0)

    assert task.template == "fetch"
    assert task.features == ["fetch"]


def test_planner_maps_door_key_lava_crossing_to_custom_composition() -> None:
    planner = MockEnvironmentPlanner(MockLLMClient())

    task = planner.plan("generate a 9x9 env with a door key task and lava crossing", seed=9)

    assert task.template == "custom"
    assert task.features == ["door_key", "lava_crossing"]
    assert task.use_custom_layout is True
    assert task.width == 9
    assert task.height == 9

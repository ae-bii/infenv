from __future__ import annotations

from infenv.llm import StructuredOutputError
from infenv.llm import complete_structured_output
from infenv.policies.llm_navigator import NAVIGATOR_SYSTEM_PROMPT
from infenv.policies.llm_navigator import NavigatorMacroResponse
from infenv.specs import TaskSpec


class RetryingLLM:
    def __init__(self):
        self.json_calls = 0
        self.text_calls = 0

    def complete_json_raw(self, *, system: str, prompt: str, schema: dict[str, object]) -> str:
        del system, prompt, schema
        self.json_calls += 1
        return "not json"

    def complete_json(
        self, *, system: str, prompt: str, schema: dict[str, object]
    ) -> dict[str, object]:
        del system, prompt, schema
        raise AssertionError("complete_json should not be called directly")

    def complete_text(self, *, system: str, prompt: str) -> str:
        del system, prompt
        self.text_calls += 1
        return '{"action": "forward", "reason": "repaired", "intent": "move ahead"}'


class StubbornLLM:
    def complete_json_raw(self, *, system: str, prompt: str, schema: dict[str, object]) -> str:
        del system, prompt, schema
        return "not json"

    def complete_json(
        self, *, system: str, prompt: str, schema: dict[str, object]
    ) -> dict[str, object]:
        del system, prompt, schema
        raise AssertionError("complete_json should not be called directly")

    def complete_text(self, *, system: str, prompt: str) -> str:
        del system, prompt
        return "still not json"


class FencedJSONLLM:
    def complete_json_raw(self, *, system: str, prompt: str, schema: dict[str, object]) -> str:
        del system, prompt, schema
        return """
Here is the decision:
```json
{"action": "forward", "reason": "fenced json", "intent": "move ahead"}
```
"""

    def complete_json(
        self, *, system: str, prompt: str, schema: dict[str, object]
    ) -> dict[str, object]:
        del system, prompt, schema
        raise AssertionError("complete_json should not be called directly")

    def complete_text(self, *, system: str, prompt: str) -> str:
        del system, prompt
        raise AssertionError("fenced json should parse without repair")


class EmptyResponseLLM:
    def __init__(self):
        self.text_calls = 0

    def complete_json_raw(self, *, system: str, prompt: str, schema: dict[str, object]) -> str:
        del system, prompt, schema
        return ""

    def complete_json(
        self, *, system: str, prompt: str, schema: dict[str, object]
    ) -> dict[str, object]:
        del system, prompt, schema
        raise AssertionError("complete_json should not be called directly")

    def complete_text(self, *, system: str, prompt: str) -> str:
        del system, prompt
        self.text_calls += 1
        raise AssertionError("empty responses should retry schema mode")


class InvalidTemplateLLM:
    def __init__(self):
        self.text_calls = 0

    def complete_json_raw(self, *, system: str, prompt: str, schema: dict[str, object]) -> str:
        del system, prompt, schema
        return """
{
  "prompt": "make a room",
  "mission": "make a room",
  "backend": "MiniGrid",
  "template": "NotATemplate",
  "env_id": null,
  "seed": 0,
  "difficulty": 1,
  "size": null,
  "width": null,
  "height": null,
  "num_rooms": null,
  "num_objects": null,
  "num_distractors": 0,
  "num_obstacles": 0,
  "colors": [],
  "object_types": [],
  "goal": {"kind": "Pickup", "text": "pick it up"},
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
        self.text_calls += 1
        return """
{
  "prompt": "make a room",
  "mission": "make a room",
  "backend": "MiniGrid",
  "template": "NotATemplate",
  "env_id": null,
  "seed": 0,
  "difficulty": 1,
  "size": null,
  "width": null,
  "height": null,
  "num_rooms": null,
  "num_objects": null,
  "num_distractors": 0,
  "num_obstacles": 0,
  "colors": [],
  "object_types": [],
  "goal": {"kind": "Pickup", "text": "pick it up"},
  "requires_navigation": true,
  "use_custom_layout": false,
  "custom_layout_hint": null
}
"""


def test_structured_output_retries_then_succeeds() -> None:
    llm = RetryingLLM()

    response = complete_structured_output(
        llm,  # type: ignore[arg-type]
        component="navigator",
        expected_type="NavigatorMacroResponse",
        system=NAVIGATOR_SYSTEM_PROMPT,
        prompt="choose an action",
        schema=NavigatorMacroResponse.model_json_schema(),
        validator=NavigatorMacroResponse.model_validate,
    )

    assert response.action == "forward"
    assert response.reason == "repaired"
    assert llm.json_calls == 1
    assert llm.text_calls == 1


def test_structured_output_parses_fenced_json_without_repair() -> None:
    llm = FencedJSONLLM()

    response = complete_structured_output(
        llm,  # type: ignore[arg-type]
        component="navigator",
        expected_type="NavigatorMacroResponse",
        system=NAVIGATOR_SYSTEM_PROMPT,
        prompt="choose an action",
        schema=NavigatorMacroResponse.model_json_schema(),
        validator=NavigatorMacroResponse.model_validate,
    )

    assert response.action == "forward"
    assert response.intent == "move ahead"


def test_structured_output_treats_empty_response_as_retry_schema() -> None:
    llm = EmptyResponseLLM()

    try:
        complete_structured_output(
            llm,  # type: ignore[arg-type]
            component="navigator",
            expected_type="NavigatorMacroResponse",
            system=NAVIGATOR_SYSTEM_PROMPT,
            prompt="choose an action",
            schema=NavigatorMacroResponse.model_json_schema(),
            validator=NavigatorMacroResponse.model_validate,
        )
    except StructuredOutputError as exc:
        assert llm.text_calls == 0
        assert [attempt.mode for attempt in exc.attempts] == ["schema", "retry_schema"]
        assert "empty response payload" in str(exc)
    else:
        raise AssertionError("expected StructuredOutputError")


def test_structured_output_failure_preserves_raw_attempts() -> None:
    llm = StubbornLLM()

    try:
        complete_structured_output(
            llm,  # type: ignore[arg-type]
            component="navigator",
            expected_type="NavigatorMacroResponse",
            system=NAVIGATOR_SYSTEM_PROMPT,
            prompt="choose an action",
            schema=NavigatorMacroResponse.model_json_schema(),
            validator=NavigatorMacroResponse.model_validate,
        )
    except StructuredOutputError as exc:
        assert exc.component == "navigator"
        assert exc.expected_type == "NavigatorMacroResponse"
        assert len(exc.attempts) == 2
        assert exc.attempts[0].mode == "schema"
        assert exc.attempts[1].mode == "repair"
        assert "not json" in exc.raw_response_text()
        assert "NavigatorMacroResponse" in str(exc)
    else:
        raise AssertionError("expected StructuredOutputError")


def test_structured_output_failure_records_payload() -> None:
    llm = InvalidTemplateLLM()

    try:
        complete_structured_output(
            llm,  # type: ignore[arg-type]
            component="planner",
            expected_type="TaskSpec",
            system="planner",
            prompt="make a room",
            schema=TaskSpec.model_json_schema(),
            validator=TaskSpec.model_validate,
        )
    except StructuredOutputError as exc:
        assert llm.text_calls == 1
        assert [attempt.mode for attempt in exc.attempts] == ["schema", "repair"]
        assert exc.attempts[0].payload is not None
        assert exc.attempts[0].payload["template"] == "NotATemplate"
        assert exc.attempts[1].payload is not None
        assert exc.attempts[1].payload["template"] == "NotATemplate"
    else:
        raise AssertionError("expected StructuredOutputError")

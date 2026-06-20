from __future__ import annotations

from infenv.llm import StructuredOutputError
from infenv.llm import complete_structured_output
from infenv.policies.llm_navigator import NAVIGATOR_SYSTEM_PROMPT
from infenv.policies.llm_navigator import NavigatorResponse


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
        return '{"action": "right", "reason": "repaired"}'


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


def test_structured_output_retries_then_succeeds() -> None:
    llm = RetryingLLM()

    response = complete_structured_output(
        llm,  # type: ignore[arg-type]
        component="navigator",
        expected_type="NavigatorResponse",
        system=NAVIGATOR_SYSTEM_PROMPT,
        prompt="choose an action",
        schema=NavigatorResponse.model_json_schema(),
        validator=NavigatorResponse.model_validate,
    )

    assert response.action == "right"
    assert response.reason == "repaired"
    assert llm.json_calls == 1
    assert llm.text_calls == 1


def test_structured_output_failure_preserves_raw_attempts() -> None:
    llm = StubbornLLM()

    try:
        complete_structured_output(
            llm,  # type: ignore[arg-type]
            component="navigator",
            expected_type="NavigatorResponse",
            system=NAVIGATOR_SYSTEM_PROMPT,
            prompt="choose an action",
            schema=NavigatorResponse.model_json_schema(),
            validator=NavigatorResponse.model_validate,
        )
    except StructuredOutputError as exc:
        assert exc.component == "navigator"
        assert exc.expected_type == "NavigatorResponse"
        assert len(exc.attempts) == 2
        assert exc.attempts[0].mode == "schema"
        assert exc.attempts[1].mode == "repair"
        assert "not json" in exc.raw_response_text()
        assert "NavigatorResponse" in str(exc)
    else:
        raise AssertionError("expected StructuredOutputError")

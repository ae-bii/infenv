from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

from infenv.llm import (
    MockLLMClient,
    OpenAIClient,
    make_llm_client,
    navigator_max_attempts,
    openai_timeout_seconds_for_role,
    planner_max_attempts,
)
from infenv.specs import TaskSpec


def test_mock_llm_plans_known_template() -> None:
    client = make_llm_client("mock", "gpt-5.5")
    payload = client.complete_json(
        system="planner",
        prompt="seed=3\ncommand=make a door key task and navigate to the goal",
        schema=TaskSpec.model_json_schema(),
    )
    task = TaskSpec.model_validate(payload)

    assert isinstance(client, MockLLMClient)
    assert task.template == "door_key"
    assert task.seed == 3
    assert task.mission == "make a door key task and navigate to the goal"


def test_mock_llm_returns_navigation_action() -> None:
    client = MockLLMClient()
    payload = client.complete_json(
        system="navigator",
        prompt="choose an action",
        schema={"type": "object", "properties": {"action": {}, "reason": {}}},
    )

    assert payload["action"] == "forward"
    assert "mock" in payload["reason"]


def test_openai_client_fails_when_api_key_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr("infenv.llm._load_dotenv_once", lambda: None)
    client = OpenAIClient("gpt-5.5")

    with pytest.raises(RuntimeError, match="OPENAI_API_KEY is missing"):
        client.complete_text(system="x", prompt="y")


def test_openai_client_uses_env_timeout_and_disables_sdk_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, dict[str, object]] = {}

    class DummyResponses:
        def create(self, **kwargs):
            captured["create"] = dict(kwargs)
            return SimpleNamespace(output_text="mock text")

    class DummyOpenAI:
        def __init__(self, **kwargs):
            captured["init"] = dict(kwargs)
            self.responses = DummyResponses()

    module = types.ModuleType("openai")
    setattr(module, "OpenAI", DummyOpenAI)
    monkeypatch.setitem(sys.modules, "openai", module)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("OPENAI_TIMEOUT_SECONDS", "12.5")

    client = OpenAIClient("gpt-5.5")
    payload = client.complete_text(system="x", prompt="y")

    assert payload == "mock text"
    assert captured["init"]["timeout"] == 12.5
    assert captured["init"]["max_retries"] == 0
    assert captured["create"]["timeout"] == 12.5


def test_openai_client_extracts_nested_json_response_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, dict[str, object]] = {}

    class DummyResponses:
        def create(self, **kwargs):
            captured["create"] = dict(kwargs)
            return SimpleNamespace(
                output_text="",
                output=[
                    SimpleNamespace(
                        content=[SimpleNamespace(text='{"action": "forward", "reason": "nested"}')]
                    )
                ],
            )

    class DummyOpenAI:
        def __init__(self, **kwargs):
            captured["init"] = dict(kwargs)
            self.responses = DummyResponses()

    module = types.ModuleType("openai")
    setattr(module, "OpenAI", DummyOpenAI)
    monkeypatch.setitem(sys.modules, "openai", module)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("OPENAI_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("INFENV_PLANNER_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("INFENV_NAVIGATOR_TIMEOUT_SECONDS", raising=False)

    client = OpenAIClient("gpt-5.5")
    payload = client.complete_json_raw(system="x", prompt="y", schema={"type": "object"})

    assert payload == '{"action": "forward", "reason": "nested"}'
    assert captured["create"]["timeout"] == 30.0


def test_openai_client_extracts_nested_text_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, dict[str, object]] = {}

    class DummyResponses:
        def create(self, **kwargs):
            captured["create"] = dict(kwargs)
            return SimpleNamespace(
                output_text="",
                output=[SimpleNamespace(content=[SimpleNamespace(text="nested text payload")])],
            )

    class DummyOpenAI:
        def __init__(self, **kwargs):
            captured["init"] = dict(kwargs)
            self.responses = DummyResponses()

    module = types.ModuleType("openai")
    setattr(module, "OpenAI", DummyOpenAI)
    monkeypatch.setitem(sys.modules, "openai", module)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("OPENAI_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("INFENV_PLANNER_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("INFENV_NAVIGATOR_TIMEOUT_SECONDS", raising=False)

    client = OpenAIClient("gpt-5.5")
    payload = client.complete_text(system="x", prompt="y")

    assert payload == "nested text payload"
    assert captured["create"]["timeout"] == 30.0


def test_openai_client_reports_empty_response_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, dict[str, object]] = {}

    class DummyResponses:
        def create(self, **kwargs):
            captured["create"] = dict(kwargs)
            return SimpleNamespace(output_text="", output=[])

    class DummyOpenAI:
        def __init__(self, **kwargs):
            captured["init"] = dict(kwargs)
            self.responses = DummyResponses()

    module = types.ModuleType("openai")
    setattr(module, "OpenAI", DummyOpenAI)
    monkeypatch.setitem(sys.modules, "openai", module)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    client = OpenAIClient("gpt-5.5")

    with pytest.raises(RuntimeError, match="response shape"):
        client.complete_text(system="x", prompt="y")


def test_openai_role_specific_timeout_overrides_shared_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_TIMEOUT_SECONDS", "30")
    monkeypatch.setenv("INFENV_PLANNER_TIMEOUT_SECONDS", "55")
    monkeypatch.setenv("INFENV_NAVIGATOR_TIMEOUT_SECONDS", "9")

    assert openai_timeout_seconds_for_role("planner") == 55.0
    assert openai_timeout_seconds_for_role("navigator") == 9.0
    assert openai_timeout_seconds_for_role("default") == 30.0


def test_role_specific_attempt_defaults_can_be_overridden(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("INFENV_PLANNER_MAX_ATTEMPTS", "4")
    monkeypatch.setenv("INFENV_NAVIGATOR_MAX_ATTEMPTS", "2")

    assert planner_max_attempts() == 4
    assert navigator_max_attempts() == 2


def test_openai_client_rejects_invalid_timeout_env(monkeypatch: pytest.MonkeyPatch) -> None:
    module = types.ModuleType("openai")
    setattr(
        module,
        "OpenAI",
        lambda **kwargs: SimpleNamespace(responses=SimpleNamespace(create=lambda **kwargs: None)),
    )
    monkeypatch.setitem(sys.modules, "openai", module)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_TIMEOUT_SECONDS", "not-a-number")

    client = OpenAIClient("gpt-5.5")

    with pytest.raises(RuntimeError, match="OPENAI_TIMEOUT_SECONDS must be a positive number"):
        client.complete_text(system="x", prompt="y")

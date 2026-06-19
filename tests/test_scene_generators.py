from __future__ import annotations

import json
import sys
from types import ModuleType
from types import SimpleNamespace
from pathlib import Path

import pytest

from infenv.cli import main
from infenv.generators import DeterministicSceneGenerator
from infenv.generators import LLMSceneGenerator
from infenv.generators import LLMSpecSceneGenerator
from infenv.generators.llm_generator import LLM_SPEC_SYSTEM_PROMPT
from infenv.generator import generate_scene
from infenv.parser import parse_prompt_deterministic


PROMPT = (
    "make a two-room warehouse with a red key, red locked door, and can on table. "
    "Goal: pick up the can."
)


def test_deterministic_scene_generator_matches_existing_compiler() -> None:
    generator = DeterministicSceneGenerator(seed=2)

    scene = generator(PROMPT)
    expected = generate_scene(parse_prompt_deterministic(PROMPT, seed=2))

    assert scene.model_dump() == expected.model_dump()


def test_llm_scene_generator_mock_falls_back_to_deterministic_scene() -> None:
    generator = LLMSceneGenerator(provider="mock", seed=2)

    scene = generator(PROMPT)

    assert (
        scene.model_dump()
        == generate_scene(parse_prompt_deterministic(PROMPT, seed=2)).model_dump()
    )


def test_llm_scene_generator_rejects_unknown_provider() -> None:
    with pytest.raises(ValueError, match="unsupported LLM provider"):
        LLMSceneGenerator(provider="bogus")


def test_llm_spec_scene_generator_mock_falls_back_to_deterministic_scene() -> None:
    generator = LLMSpecSceneGenerator(provider="mock", seed=2)

    scene = generator(PROMPT)

    assert (
        scene.model_dump()
        == generate_scene(parse_prompt_deterministic(PROMPT, seed=2)).model_dump()
    )


def test_llm_spec_scene_generator_rejects_unknown_provider() -> None:
    with pytest.raises(ValueError, match="unsupported LLM provider"):
        LLMSpecSceneGenerator(provider="bogus")


def test_llm_spec_scene_generator_passes_openai_base_url(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.com/v1")
    monkeypatch.setenv("OPENAI_TIMEOUT_SECONDS", "12.5")

    prompt = "generate a maze with a blue key, a locked blue door, and a goal tile behind the door."
    expected = generate_scene(parse_prompt_deterministic(prompt, seed=2))
    raw_payload = expected.model_dump()
    raw_payload["goal"]["target"] = "goal"
    captured: dict[str, str] = {}
    create_kwargs: dict[str, object] = {}

    class FakeResponses:
        def create(self, **kwargs):  # noqa: ANN003
            create_kwargs.update(kwargs)
            return SimpleNamespace(output_text=json.dumps(raw_payload))

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.responses = FakeResponses()

    fake_module = ModuleType("openai")
    setattr(fake_module, "OpenAI", FakeOpenAI)
    monkeypatch.setitem(sys.modules, "openai", fake_module)

    generator = LLMSpecSceneGenerator(provider="openai", seed=2)
    scene = generator(prompt)

    assert scene.model_dump() == expected.model_dump()
    assert captured["base_url"] == "https://example.com/v1"
    assert create_kwargs["instructions"] == LLM_SPEC_SYSTEM_PROMPT
    assert create_kwargs["input"] == f"Seed: 2\n\nUser prompt:\n{prompt}"
    assert create_kwargs["timeout"] == 12.5


def test_generate_cli_supports_llm_generator_mock(tmp_path: Path, capsys) -> None:
    save_dir = tmp_path / "llm_generate"

    exit_code = main(
        [
            "generate",
            "--prompt",
            PROMPT,
            "--seed",
            "2",
            "--generator",
            "llm",
            "--llm-provider",
            "mock",
            "--json",
            "--render",
            "--save-dir",
            str(save_dir),
        ]
    )

    output = capsys.readouterr().out
    lines = output.splitlines()
    payload = json.loads("\n".join(lines[:-2]))

    assert exit_code == 0
    assert payload["seed"] == 2
    assert lines[-2] == f"spec: {save_dir / 'spec.json'}"
    assert lines[-1] == f"preview: {save_dir / 'preview.png'}"
    assert (save_dir / "spec.json").exists()
    assert (save_dir / "preview.png").exists()


def test_generate_cli_supports_llm_spec_generator_mock(tmp_path: Path, capsys) -> None:
    save_dir = tmp_path / "llm_spec_generate"

    exit_code = main(
        [
            "generate",
            "--prompt",
            PROMPT,
            "--seed",
            "2",
            "--generator",
            "llm-spec",
            "--llm-provider",
            "mock",
            "--json",
            "--render",
            "--save-dir",
            str(save_dir),
        ]
    )

    output = capsys.readouterr().out
    lines = output.splitlines()
    payload = json.loads("\n".join(lines[:-2]))

    assert exit_code == 0
    assert payload["seed"] == 2
    assert lines[-2] == f"spec: {save_dir / 'spec.json'}"
    assert lines[-1] == f"preview: {save_dir / 'preview.png'}"
    assert (save_dir / "spec.json").exists()
    assert (save_dir / "preview.png").exists()

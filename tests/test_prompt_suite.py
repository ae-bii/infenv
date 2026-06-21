from __future__ import annotations

from pathlib import Path

from infenv.batch import PromptCase as BatchPromptCase
from infenv.generate_batch import PromptCase as GenerateBatchPromptCase
from infenv.prompt_suite import PromptCase
from infenv.prompt_suite import load_prompt_cases
from infenv.prompt_suite import prompt_suite_path


def test_prompt_case_is_shared_between_batch_modules() -> None:
    assert BatchPromptCase is GenerateBatchPromptCase is PromptCase


def test_load_prompt_cases_reads_yaml_list(tmp_path: Path) -> None:
    prompts_path = tmp_path / "prompts.yaml"
    prompts_path.write_text(
        "\n".join(
            [
                "- name: door_key",
                '  prompt: "Create a locked room with a red key."',
                "",
            ]
        ),
        encoding="utf-8",
    )

    cases = load_prompt_cases(prompts_path)

    assert len(cases) == 1
    assert cases[0].name == "door_key"
    assert cases[0].prompt == "Create a locked room with a red key."


def test_prompt_suite_path_resolves_broad_suite() -> None:
    path = prompt_suite_path("broad-natural")

    assert path.name == "broad_natural_prompts.yaml"

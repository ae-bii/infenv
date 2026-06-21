from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest

from infenv.batch import BatchPolicyName
from infenv.batch import run_batch
from infenv.cli import main
from infenv.prompt_suite import prompt_suite_path


def test_run_batch_writes_aggregate_outputs(tmp_path: Path) -> None:
    prompts_path = tmp_path / "prompts.yaml"
    prompts_path.write_text(
        "\n".join(
            [
                "- name: door_key",
                '  prompt: "Create a locked room with a red key, a red door, and a goal behind the door. Navigate to the goal."',
                "",
            ]
        ),
        encoding="utf-8",
    )

    result = run_batch(
        prompts_path,
        [0],
        save_dir=tmp_path / "batch",
        policy_name="llm",
        llm_provider="mock",
        save_frames=False,
        no_progress=True,
    )

    assert result.metrics.num_prompts == 1
    assert result.metrics.num_runs == 1
    assert result.metrics.parse_success_rate == 1.0
    assert (tmp_path / "batch" / "results.json").exists()
    assert (tmp_path / "batch" / "summary.md").exists()
    assert (tmp_path / "batch" / "runs" / "door_key_seed_0" / "trace.json").exists()


def test_batch_cli_prints_summary(tmp_path: Path, capsys) -> None:
    prompts_path = tmp_path / "prompts.yaml"
    prompts_path.write_text(
        "\n".join(
            [
                "- name: door_key",
                '  prompt: "Create a locked room with a red key, a red door, and a goal behind the door. Navigate to the goal."',
                "",
            ]
        ),
        encoding="utf-8",
    )

    exit_code = main(
        [
            "batch",
            "--prompts",
            str(prompts_path),
            "--seeds",
            "0",
            "--save-dir",
            str(tmp_path / "batch_cli"),
            "--llm-provider",
            "mock",
            "--policy",
            "llm",
            "--no-progress",
        ]
    )
    output = capsys.readouterr().out

    assert exit_code == 0
    assert "Batch summary" in output
    payload = json.loads((tmp_path / "batch_cli" / "results.json").read_text(encoding="utf-8"))
    assert payload["metrics"]["num_runs"] == 1


def test_run_batch_writes_case_artifacts(tmp_path: Path) -> None:
    prompts_path = tmp_path / "prompts.yaml"
    prompts_path.write_text(
        "\n".join(
            [
                "- name: obstructed_maze",
                '  prompt: "Make an obstructed maze."',
                "",
            ]
        ),
        encoding="utf-8",
    )

    result = run_batch(
        prompts_path,
        [0],
        save_dir=tmp_path / "batch_case",
        policy_name="llm",
        llm_provider="mock",
        save_frames=False,
        no_progress=True,
    )

    run_dir = Path(result.runs[0].run_dir)
    assert (run_dir / "case_result.json").exists()
    assert (run_dir / "case_summary.md").exists()


def test_prompt_suite_path_resolves_broad_suite() -> None:
    path = prompt_suite_path("broad-natural")

    assert path.name == "broad_natural_prompts.yaml"


@pytest.mark.parametrize("policy_name", ["keyboard", "replay"])
def test_run_batch_rejects_interactive_policies(tmp_path: Path, policy_name: str) -> None:
    prompts_path = tmp_path / "prompts.yaml"
    prompts_path.write_text(
        "\n".join(
            [
                "- name: door_key",
                '  prompt: "Create a locked room with a red key, a red door, and a goal behind the door. Navigate to the goal."',
                "",
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="interactive or replay"):
        run_batch(
            prompts_path,
            [0],
            save_dir=tmp_path / "batch",
            policy_name=cast(BatchPolicyName, policy_name),
            llm_provider="mock",
            save_frames=False,
            no_progress=True,
        )

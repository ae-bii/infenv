from __future__ import annotations

import json
from pathlib import Path

from infenv.cli import main


def test_batch_cli_writes_outputs_and_prints_summary(tmp_path: Path, capsys) -> None:
    prompts_path = tmp_path / "prompts.yaml"
    prompts_path.write_text(
        "\n".join(
            [
                "- name: key_can",
                '  prompt: "make a two-room warehouse with a red locked door, a red key in the first room, and a can on a table in the second room. Goal: pick up the can."',
                "- name: maze_goal",
                '  prompt: "generate a maze with a blue key, a locked blue door, and a goal tile behind the door."',
                "",
            ]
        ),
        encoding="utf-8",
    )
    save_dir = tmp_path / "batch_output"

    exit_code = main(
        [
            "batch",
            "--prompts",
            str(prompts_path),
            "--seeds",
            "0",
            "1",
            "--save-dir",
            str(save_dir),
        ]
    )

    output = capsys.readouterr().out
    results_path = save_dir / "results.json"
    summary_path = save_dir / "summary.md"

    assert exit_code == 0
    assert "Batch summary" in output
    assert "num_prompts" in output
    assert results_path.exists()
    assert summary_path.exists()
    assert (save_dir / "screenshots" / "key_can_seed0.png").exists()
    assert (save_dir / "specs" / "key_can_seed0.json").exists()
    assert (save_dir / "traces" / "key_can_seed0.json").exists()

    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload["metrics"]["num_prompts"] == 2
    assert payload["metrics"]["num_worlds"] == 4
    assert payload["metrics"]["generation_success_rate"] == 1.0


def test_batch_cli_runs_policy_and_writes_policy_outputs(tmp_path: Path, capsys) -> None:
    prompts_path = tmp_path / "prompts.yaml"
    prompts_path.write_text(
        "\n".join(
            [
                "- name: key_can",
                '  prompt: "make a two-room warehouse with a red locked door, a red key in the first room, and a can on a table in the second room. Goal: pick up the can."',
                "",
            ]
        ),
        encoding="utf-8",
    )
    save_dir = tmp_path / "batch_policy_output"

    exit_code = main(
        [
            "batch",
            "--prompts",
            str(prompts_path),
            "--seeds",
            "0",
            "--policy",
            "scripted",
            "--obs-mode",
            "symbolic",
            "--reward-mode",
            "sparse",
            "--save-frames",
            "--save-dir",
            str(save_dir),
        ]
    )

    output = capsys.readouterr().out
    results_path = save_dir / "results.json"
    summary_path = save_dir / "summary.md"
    payload = json.loads(results_path.read_text(encoding="utf-8"))

    assert exit_code == 0
    assert "policy_success_rate" in output
    assert results_path.exists()
    assert summary_path.exists()
    assert payload["policy_name"] == "scripted"
    assert payload["metrics"]["policy_success_rate"] == 1.0
    assert payload["metrics"]["average_steps_to_success"] > 0
    assert (save_dir / "scenes" / "key_can_seed0.json").exists()
    assert (save_dir / "screenshots" / "key_can_seed0.png").exists()
    assert (save_dir / "specs" / "key_can_seed0.json").exists()
    assert (save_dir / "traces" / "key_can_seed0.json").exists()
    assert (save_dir / "traces" / "key_can_seed0_policy.json").exists()
    assert (save_dir / "validator_reports" / "key_can_seed0.json").exists()
    assert any((save_dir / "frames" / "key_can_seed0").glob("*.png"))

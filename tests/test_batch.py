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

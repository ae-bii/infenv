from __future__ import annotations

import json
from pathlib import Path

from infenv.cli import main
from infenv.generator import generate_scene
from infenv.parser import parse_prompt


PROMPT = (
    "make a two-room warehouse with a red key, red locked door, and can on table. "
    "Goal: pick up the can."
)


def test_run_cli_with_scripted_policy_writes_trace_and_scene(tmp_path: Path, capsys) -> None:
    save_dir = tmp_path / "run"

    exit_code = main(
        [
            "run",
            "--prompt",
            PROMPT,
            "--policy",
            "scripted",
            "--seed",
            "2",
            "--max-steps",
            "50",
            "--save-dir",
            str(save_dir),
            "--json",
        ]
    )

    output = capsys.readouterr().out
    payload = json.loads(output)

    assert exit_code == 0
    assert payload["success"] is True
    assert payload["trace"]
    assert (save_dir / "scene_spec.json").exists()
    assert (save_dir / "trace.json").exists()


def test_replay_cli_replays_runner_trace(tmp_path: Path, capsys) -> None:
    run_dir = tmp_path / "run"

    run_exit = main(
        [
            "run",
            "--prompt",
            PROMPT,
            "--policy",
            "scripted",
            "--seed",
            "2",
            "--max-steps",
            "50",
            "--save-dir",
            str(run_dir),
        ]
    )
    assert run_exit == 0

    replay_exit = main(
        [
            "replay",
            "--scene",
            str(run_dir / "scene_spec.json"),
            "--trace",
            str(run_dir / "trace.json"),
            "--render",
        ]
    )
    output = capsys.readouterr().out

    assert replay_exit == 0
    assert "policy: replay" in output
    assert (run_dir / "replay" / "trace.json").exists()
    assert any((run_dir / "replay" / "frames").glob("*.png"))


def test_record_cli_writes_episode_artifacts(tmp_path: Path, capsys) -> None:
    save_dir = tmp_path / "dataset"

    exit_code = main(
        [
            "record",
            "--prompt",
            PROMPT,
            "--policy",
            "scripted",
            "--episodes",
            "2",
            "--seed",
            "2",
            "--save-dir",
            str(save_dir),
        ]
    )
    output = capsys.readouterr().out

    assert exit_code == 0
    assert "Record complete." in output
    for episode_index in range(2):
        episode_dir = save_dir / f"episode_{episode_index:04d}"
        assert (episode_dir / "scene_spec.json").exists()
        assert (episode_dir / "trace.json").exists()
        assert (episode_dir / "events.json").exists()
        assert (episode_dir / "summary.json").exists()


def test_run_cli_accepts_saved_scene(tmp_path: Path, capsys) -> None:
    scene = generate_scene(
        parse_prompt(
            PROMPT,
            seed=2,
        )
    )
    scene_path = tmp_path / "scene.json"
    scene_path.write_text(scene.model_dump_json(indent=2) + "\n", encoding="utf-8")
    save_dir = tmp_path / "run_scene"

    exit_code = main(
        [
            "run",
            "--scene",
            str(scene_path),
            "--policy",
            "scripted",
            "--max-steps",
            "50",
            "--save-dir",
            str(save_dir),
            "--json",
        ]
    )

    output = capsys.readouterr().out
    payload = json.loads(output)

    assert exit_code == 0
    assert payload["success"] is True
    assert (save_dir / "scene_spec.json").exists()
    assert (save_dir / "trace.json").exists()

from __future__ import annotations

import json
from pathlib import Path

from infenv.cli import main


def test_cli_parse_compile_and_generate(tmp_path: Path, capsys) -> None:
    parse_exit = main(
        [
            "parse",
            "--prompt",
            "/generate make a door key task and navigate to the goal",
            "--llm-provider",
            "mock",
            "--json-output",
        ]
    )
    parse_payload = json.loads(capsys.readouterr().out)
    assert parse_exit == 0
    assert parse_payload["action"] == "generate_environment"
    assert parse_payload["prompt"] == "make a door key task and navigate to the goal"

    compile_exit = main(
        [
            "compile",
            "--prompt",
            "make a door key task and navigate to the goal",
            "--llm-provider",
            "mock",
            "--json-output",
        ]
    )
    compile_payload = json.loads(capsys.readouterr().out)
    assert compile_exit == 0
    assert compile_payload["env_id"] == "MiniGrid-DoorKey-8x8-v0"

    save_dir = tmp_path / "generated"
    generate_exit = main(
        [
            "generate",
            "--prompt",
            "/generate make a door key task and navigate to the goal",
            "--llm-provider",
            "mock",
            "--save-dir",
            str(save_dir),
        ]
    )
    output = capsys.readouterr().out
    assert generate_exit == 0
    assert "generated:" in output
    assert (save_dir / "command.txt").exists()
    assert (save_dir / "task_spec.json").exists()
    assert (save_dir / "resolved_env_spec.json").exists()
    assert (save_dir / "preview.png").exists()

    custom_dir = tmp_path / "custom-generated"
    custom_exit = main(
        [
            "generate",
            "--prompt",
            "Make an obstructed maze",
            "--llm-provider",
            "mock",
            "--save-dir",
            str(custom_dir),
        ]
    )
    custom_output = capsys.readouterr().out
    custom_payload = json.loads((custom_dir / "resolved_env_spec.json").read_text(encoding="utf-8"))
    assert custom_exit == 0
    assert "generated:" in custom_output
    assert custom_payload["template"] == "custom"
    assert custom_payload["scene"] is not None


def test_cli_run_replay_and_lookup_commands(tmp_path: Path, capsys) -> None:
    run_dir = tmp_path / "run"
    run_exit = main(
        [
            "run",
            "--env-id",
            "MiniGrid-FourRooms-v0",
            "--policy",
            "mock",
            "--save-dir",
            str(run_dir),
            "--no-progress",
        ]
    )
    run_output = capsys.readouterr().out
    assert run_exit == 0
    assert "policy: mock" in run_output
    assert (run_dir / "trace.json").exists()

    replay_dir = tmp_path / "replay"
    replay_exit = main(
        [
            "replay",
            "--resolved-env-spec",
            str(run_dir / "resolved_env_spec.json"),
            "--trace",
            str(run_dir / "trace.json"),
            "--save-dir",
            str(replay_dir),
            "--no-progress",
        ]
    )
    replay_output = capsys.readouterr().out
    assert replay_exit == 0
    assert "policy: replay" in replay_output
    assert (replay_dir / "trace.json").exists()

    templates_exit = main(["list-templates"])
    templates_output = capsys.readouterr().out
    assert templates_exit == 0
    assert "door_key" in templates_output

    envs_exit = main(["list-envs"])
    envs_output = capsys.readouterr().out
    assert envs_exit == 0
    assert "MiniGrid-FourRooms-v0" in envs_output

    validate_exit = main(
        [
            "validate-agent",
            "--prompt",
            "make a lava gap task and navigate to the goal",
            "--llm-provider",
            "mock",
            "--save-dir",
            str(tmp_path / "validate"),
            "--no-progress",
        ]
    )
    validate_output = capsys.readouterr().out
    assert validate_exit == 0
    assert "valid: True" in validate_output


def test_cli_agent_runs_full_harness(tmp_path: Path, capsys) -> None:
    save_dir = tmp_path / "agent"
    exit_code = main(
        [
            "agent",
            "--prompt",
            "/generate make a door key task and navigate to the goal",
            "--llm-provider",
            "mock",
            "--save-dir",
            str(save_dir),
            "--no-progress",
        ]
    )
    output = capsys.readouterr().out

    assert exit_code == 0
    assert "done:" in output
    assert "planner plan:" in output
    assert (save_dir / "trace.json").exists()
    assert (save_dir / "summary.md").exists()


def test_tui_command_exists(capsys) -> None:
    exit_code = main(["tui", "--help"])
    output = capsys.readouterr().out

    assert exit_code == 0
    assert "Launch the full-screen interactive harness." in output


def test_generate_batch_command_exists(capsys) -> None:
    exit_code = main(["generate-batch", "--help"])
    output = capsys.readouterr().out

    assert exit_code == 0
    assert "generate a batch of environment specs" in output.lower()

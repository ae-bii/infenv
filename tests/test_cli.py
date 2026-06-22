from __future__ import annotations

import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from infenv.cli import _normalize_env_prompt
from infenv.cli import main
from infenv.specs import ResolvedEnvSpec
from infenv.specs import TaskSpec


def test_cli_parse_compile_and_generate(tmp_path: Path, capsys) -> None:
    parse_exit = main(
        [
            "parse-command",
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


def test_explicit_cli_commands_bypass_command_parser(monkeypatch, tmp_path: Path, capsys) -> None:
    def exploding_parse_command(*args, **kwargs):
        del args, kwargs
        raise AssertionError("explicit CLI commands should not call parse_command")

    class FakePlanner:
        def plan(self, prompt: str, *, seed: int):
            assert prompt == "make a door key task and navigate to the goal"
            del seed
            return TaskSpec(prompt=prompt, mission=prompt, template="empty")

    def fake_agent_run(self, config, *, save_dir):
        assert config.prompt == "make a door key task and navigate to the goal"
        save_dir.mkdir(parents=True, exist_ok=True)
        task = TaskSpec(prompt=config.prompt, mission=config.prompt, template="empty")
        resolved = ResolvedEnvSpec(
            template="empty",
            mission=config.prompt,
            seed=config.seed,
            task=task,
            env_id="MiniGrid-Empty-5x5-v0",
            kwargs={},
        )
        return {
            "task": task.model_dump(mode="json"),
            "resolved": resolved.model_dump(mode="json"),
            "run": {"steps": 0, "total_reward": 0.0},
        }

    monkeypatch.setattr("infenv.cli.parse_command", exploding_parse_command)
    monkeypatch.setattr("infenv.agent_loop.AgentHarness.run", fake_agent_run)
    monkeypatch.setattr(
        "infenv.cli._plan_task",
        lambda prompt, **kwargs: FakePlanner().plan(prompt, seed=kwargs["seed"]),
    )
    monkeypatch.setattr("infenv.cli.make_planner", lambda *args, **kwargs: FakePlanner())

    agent_dir = tmp_path / "agent"
    agent_exit = main(
        [
            "agent",
            "--prompt",
            "/generate make a door key task and navigate to the goal",
            "--llm-provider",
            "mock",
            "--save-dir",
            str(agent_dir),
            "--no-progress",
        ]
    )
    agent_output = capsys.readouterr().out
    assert agent_exit == 0
    assert "done:" in agent_output

    compile_exit = main(
        [
            "compile",
            "--prompt",
            "/generate make a door key task and navigate to the goal",
            "--llm-provider",
            "mock",
            "--json-output",
        ]
    )
    compile_payload = json.loads(capsys.readouterr().out)
    assert compile_exit == 0
    assert compile_payload["template"] == "empty"

    monkeypatch.setattr("infenv.cli.make_llm_client", lambda *args, **kwargs: object())
    monkeypatch.setattr("infenv.cli.make_planner", lambda *args, **kwargs: FakePlanner())

    generate_dir = tmp_path / "generate"
    generate_exit = main(
        [
            "generate",
            "--prompt",
            "/generate make a door key task and navigate to the goal",
            "--llm-provider",
            "mock",
            "--save-dir",
            str(generate_dir),
        ]
    )
    generate_output = capsys.readouterr().out
    assert generate_exit == 0
    assert "generated:" in generate_output
    assert (generate_dir / "resolved_env_spec.json").exists()


def test_normalize_env_prompt_strips_generate_prefix() -> None:
    assert _normalize_env_prompt("   /generate  make a door key task   ") == "make a door key task"
    with pytest.raises(ValueError):
        _normalize_env_prompt("   /generate   ")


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


def test_run_command_help_is_generic(capsys) -> None:
    exit_code = main(["run", "--help"])
    output = capsys.readouterr().out

    assert exit_code == 0
    assert "sb3" not in output.lower()


def test_cli_import_does_not_import_pygame() -> None:
    sys.modules.pop("pygame", None)
    sys.modules.pop("infenv.cli", None)

    importlib.import_module("infenv.cli")

    assert "pygame" not in sys.modules


def test_runtime_import_suppresses_pygame_warning() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from infenv.runtime import MiniGridRuntime; print('ok')",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "pkg_resources is deprecated as an API" not in result.stderr
    assert result.stdout.strip() == "ok"


def test_generate_batch_command_exists(capsys) -> None:
    exit_code = main(["generate-batch", "--help"])
    output = capsys.readouterr().out

    assert exit_code == 0
    assert "generate a batch of environment specs" in output.lower()

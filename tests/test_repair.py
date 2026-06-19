from __future__ import annotations

from pathlib import Path

from infenv.cli import main
from infenv.generator import generate_scene
from infenv.parser import parse_prompt
from infenv.repair import generate_with_repair
from infenv.validator import validate_scene


PROMPT = (
    "make a two-room warehouse with a red key, red locked door, and can on table. "
    "Goal: pick up the can."
)


def test_generate_with_repair_retries_with_validator_feedback(tmp_path: Path) -> None:
    base_scene = generate_scene(parse_prompt(PROMPT, seed=2))
    invalid_scene = base_scene.model_copy(deep=True)
    assert invalid_scene.goal is not None
    invalid_scene.objects = [
        obj for obj in invalid_scene.objects if obj.id != invalid_scene.goal.target
    ]

    repair_contexts: list[str | None] = []

    def generator(prompt: str, repair_context: str | None = None):
        repair_contexts.append(repair_context)
        if repair_context is None:
            return invalid_scene
        return base_scene

    result = generate_with_repair(
        PROMPT,
        generator,
        validate_scene,
        max_attempts=3,
        save_dir=tmp_path / "repair",
    )

    assert result.model_dump() == base_scene.model_dump()
    assert repair_contexts[0] is None
    assert repair_contexts[1] is not None
    assert "Validator errors:" in repair_contexts[1]
    assert (tmp_path / "repair" / "attempt_01_spec.json").exists()
    assert (tmp_path / "repair" / "attempt_01_report.json").exists()


def test_generate_with_repair_fixes_generic_goal_target(tmp_path: Path) -> None:
    prompt = "generate a maze with a blue key, a locked blue door, and a goal tile behind the door."
    base_scene = generate_scene(parse_prompt(prompt, seed=2))
    assert base_scene.goal is not None
    invalid_scene = base_scene.model_copy(
        update={"goal": base_scene.goal.model_copy(update={"target": "key"})}
    )

    def generator(prompt: str, repair_context: str | None = None):
        del prompt, repair_context
        return invalid_scene

    result = generate_with_repair(
        prompt,
        generator,
        validate_scene,
        max_attempts=1,
        save_dir=tmp_path / "repair_goal",
    )

    assert result.model_dump() == base_scene.model_dump()
    assert (tmp_path / "repair_goal" / "attempt_01_spec.json").exists()
    assert (tmp_path / "repair_goal" / "attempt_01_report.json").exists()


def test_generate_with_repair_recovers_from_generator_exception(tmp_path: Path) -> None:
    prompt = (
        "make a warehouse with a maze inside. there should be three doors and three keys "
        "with 3 different colors respectively. goal tile is at the end of the maze"
    )
    base_scene = generate_scene(parse_prompt(prompt, seed=2))
    calls: list[str | None] = []

    def generator(prompt: str, repair_context: str | None = None):
        del prompt
        calls.append(repair_context)
        if repair_context is None:
            raise ValueError("goal target could not be resolved")
        return base_scene

    result = generate_with_repair(
        prompt,
        generator,
        validate_scene,
        max_attempts=3,
        save_dir=tmp_path / "repair_exception",
    )

    assert result.model_dump() == base_scene.model_dump()
    assert calls[0] is None
    assert calls[1] is not None


def test_generate_cli_accepts_repair_attempts(tmp_path: Path) -> None:
    save_dir = tmp_path / "generate"

    exit_code = main(
        [
            "generate",
            "--prompt",
            PROMPT,
            "--seed",
            "2",
            "--repair-attempts",
            "2",
            "--save-dir",
            str(save_dir),
        ]
    )

    assert exit_code == 0
    assert (save_dir / "spec.json").exists()
    assert (save_dir / "preview.png").exists()

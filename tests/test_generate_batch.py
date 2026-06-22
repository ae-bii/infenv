from __future__ import annotations

import json
from pathlib import Path

from infenv.compiler import compile_task
from infenv.generate_batch import run_generate_batch
from infenv.generate_batch import validate_generated_env_spec
from infenv.specs import TaskSpec


def test_generate_batch_writes_artifacts(tmp_path: Path) -> None:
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

    result = run_generate_batch(
        prompts_path,
        [0],
        save_dir=tmp_path / "generated",
        llm_provider="mock",
        no_progress=True,
    )

    assert result.metrics.num_prompts == 1
    assert result.metrics.num_runs == 1
    assert result.metrics.planner_success_rate == 1.0
    assert (tmp_path / "generated" / "results.json").exists()
    assert (tmp_path / "generated" / "summary.md").exists()
    assert (tmp_path / "generated" / "cases" / "door_key_seed_0" / "task_spec.json").exists()
    assert (
        tmp_path / "generated" / "cases" / "door_key_seed_0" / "resolved_env_spec.json"
    ).exists()
    assert (tmp_path / "generated" / "cases" / "door_key_seed_0" / "preview.png").exists()
    assert result.cases[0].validation_passed is True
    payload = json.loads((tmp_path / "generated" / "results.json").read_text(encoding="utf-8"))
    assert payload["metrics"]["num_runs"] == 1


def test_generated_custom_scene_bounds_are_valid() -> None:
    task = TaskSpec(
        prompt="Make a 9x9 room with a door and key",
        mission="Make a 9x9 room with a door and key",
        template="custom",
        size=9,
    )
    resolved = compile_task(task)

    checks = validate_generated_env_spec(resolved)

    assert resolved.scene is not None
    assert any(check.name == "custom_scene_dimensions" and check.passed for check in checks)
    assert any(check.name == "custom_scene_agent_bounds" and check.passed for check in checks)
    assert any(check.name == "custom_scene_object_bounds" and check.passed for check in checks)
    assert any(check.name == "runtime_reset" and check.passed for check in checks)
    assert any(check.name == "runtime_render" and check.passed for check in checks)


def test_generate_batch_put_near_prompt_uses_put_near_template(tmp_path: Path) -> None:
    prompts_path = tmp_path / "prompts.yaml"
    prompts_path.write_text(
        "\n".join(
            [
                "- name: put_near",
                '  prompt: "Create a task where the agent must put one object near another object."',
                "",
            ]
        ),
        encoding="utf-8",
    )

    result = run_generate_batch(
        prompts_path,
        [0],
        save_dir=tmp_path / "generated",
        llm_provider="mock",
        no_progress=True,
    )

    case = result.cases[0]
    task_payload = json.loads(Path(case.task_path).read_text(encoding="utf-8"))
    resolved_payload = json.loads(Path(case.resolved_path).read_text(encoding="utf-8"))
    validation_payload = json.loads(Path(case.validation_path).read_text(encoding="utf-8"))

    assert task_payload["template"] == "put_near"
    assert resolved_payload["env_id"].startswith("MiniGrid-PutNear-")
    assert case.validation_passed is True
    assert any(
        check["name"] == "prompt_intent_preserved" and check["passed"] is True
        for check in validation_payload
    )


def test_validate_generated_env_spec_fails_semantic_mismatch_for_put_near() -> None:
    task = TaskSpec(
        prompt="Create a task where the agent must put one object near another object.",
        mission="Create a task where the agent must put one object near another object.",
        template="empty",
        size=8,
    )
    resolved = compile_task(task)

    checks = validate_generated_env_spec(resolved)

    assert any(
        check.name == "prompt_intent_preserved"
        and check.passed is False
        and "expected=put_near actual=empty" in check.message
        for check in checks
    )

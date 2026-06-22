from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType


def _load_script_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_sb3_rollout.py"
    spec = importlib.util.spec_from_file_location("test_run_sb3_rollout_script", script_path)
    if spec is None or spec.loader is None:
        raise AssertionError("could not load run_sb3_rollout.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_run_sb3_rollout_help(capsys) -> None:
    module = _load_script_module()

    try:
        module.run_rollout(["--help"])
    except SystemExit as exc:
        assert exc.code == 0

    output = capsys.readouterr().out
    assert "--sb3-model" in output
    assert "--resolved-env-spec" in output


def test_run_sb3_rollout_with_fake_sb3(tmp_path: Path) -> None:
    module = _load_script_module()

    fake_sb3 = ModuleType("stable_baselines3")

    class FakeModel:
        def predict(self, obs, deterministic=True):
            del obs, deterministic
            return 2, None

    class FakePPO:
        @staticmethod
        def load(path: str):
            del path
            return FakeModel()

    setattr(fake_sb3, "PPO", FakePPO)
    original = sys.modules.get("stable_baselines3")
    sys.modules["stable_baselines3"] = fake_sb3
    try:
        model_path = tmp_path / "model.zip"
        model_path.write_text("demo", encoding="utf-8")
        run_dir = tmp_path / "rollout"
        exit_code = module.run_rollout(
            [
                "--prompt",
                "Create a lava gap environment where the agent must cross safely and reach the goal.",
                "--llm-provider",
                "mock",
                "--sb3-model",
                str(model_path),
                "--save-dir",
                str(run_dir),
                "--max-steps",
                "5",
                "--no-progress",
            ]
        )
    finally:
        if original is None:
            sys.modules.pop("stable_baselines3", None)
        else:
            sys.modules["stable_baselines3"] = original

    assert exit_code == 0
    assert (run_dir / "resolved_env_spec.json").exists()
    assert (run_dir / "trace.json").exists()
    assert (run_dir / "summary.md").exists()

# Repository Guidelines

## Project Structure & Module Organization
Core code lives in `src/infenv/`. The main harness flow is split across modules such as `cli.py`, `tui.py`, `agent_loop.py`, `planner.py`, `compiler.py`, `runtime.py`, and `runner.py`. Policy implementations live under `src/infenv/policies/`. Prompt suites and fixtures live in `prompts/`. Tests mirror the runtime surface in `tests/`. Supporting scripts live in `scripts/`. Generated artifacts belong in `outputs/` and should not be treated as source files.

## Build, Test, and Development Commands
- `uv sync`: install project and dev dependencies into the local environment.
- `UV_CACHE_DIR=.uv-cache uv run python -m infenv --help`: show CLI help.
- `UV_CACHE_DIR=.uv-cache uv run python -m infenv tui`: launch the TUI.
- `UV_CACHE_DIR=.uv-cache uv run python -m infenv generate-batch --prompts prompts/challenge_prompts.yaml --seeds 0 1 2 --llm-provider mock --save-dir outputs/generated_batch --no-progress`: generate environments without running a policy.
- `UV_CACHE_DIR=.uv-cache uv run python -m infenv agent --prompt "..." --save-dir outputs/demo`: run the full planner -> env -> navigator loop.
- `UV_CACHE_DIR=.uv-cache uv run pytest -q`: run the full test suite.
- `UV_CACHE_DIR=.uv-cache uv run ty check`: run static type checks.
- `UV_CACHE_DIR=.uv-cache uv run ruff format src tests scripts`: format the codebase.

## CLI Surface
Public commands are `agent`, `generate`, `run`, `batch`, `generate-batch`, `replay`, `tui`, `list-templates`, and `list-envs`.
Developer helpers are `parse-command`, `compile`, and `validate-agent`.
`batch` is for non-interactive policies only; `pixel_stub` is canonical and `vision_stub` / `controller_stub` are aliases. Use `run --policy keyboard` for local manual play.

## Coding Style & Naming Conventions
Target Python 3.11, use 4-space indentation, and add type hints on public functions and models. Prefer `snake_case` for modules, functions, and variables, and `PascalCase` for classes and Pydantic models. Keep functions small and schema-first where possible. Use `apply_patch` for manual edits. Prefer `rg` for search and avoid destructive git commands unless explicitly requested.

## Testing Guidelines
Tests use `pytest`. Add focused tests near the affected area with names like `test_<behavior>.py` and `test_<scenario>()`. When touching parser, planner, compiler, runtime, navigator, or TUI behavior, add or update tests and finish with a full `pytest -q` run, not only a targeted subset.

## Commit & Pull Request Guidelines
Recent history uses short imperative commit messages such as `Add custom MiniGrid scene synthesis` and `Improve navigator execution and run artifacts`. Keep commits scoped to one coherent change. Pull requests should explain the user-visible behavior change, list verification commands run, and include screenshots or artifact paths when TUI/demo output changes.

## Security & Configuration Tips
Configuration is loaded from `.env`. Keep secrets such as `OPENAI_API_KEY` out of git. Use `mock` mode for offline tests and demos. Prefer `UV_CACHE_DIR=.uv-cache` so local cache writes stay inside the repository workspace.

## Demo Commands
Codex-safe offline demo:

```bash
UV_CACHE_DIR=.uv-cache uv run python -m infenv agent \
  --prompt "make a door key task with a locked red door, a red key, and a goal behind the door. Navigate to the goal." \
  --llm-provider mock \
  --save-dir outputs/mock_demo \
  --no-progress
```

Reviewer demo:

```bash
UV_CACHE_DIR=.uv-cache uv run python scripts/reviewer_demo.py --llm-provider mock --no-progress
```

Keyboard play is available for manual local use:

```bash
UV_CACHE_DIR=.uv-cache uv run python -m infenv run --env-id MiniGrid-Empty-8x8-v0 --policy keyboard --save-dir outputs/keyboard_empty
```

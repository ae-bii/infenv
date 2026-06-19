# Repository Guidelines

## Project Structure & Module Organization
Core code lives in `src/infenv/`. Key modules are `parser.py`, `generator.py`, `world.py`, `agent.py`, `verifier.py`, `batch.py`, and `demo.py`. CLI entrypoints are in `cli.py` and `__main__.py`. Tests mirror the runtime surface in `tests/` (for example, `test_parser.py`, `test_validator.py`, `test_demo.py`). Prompt fixtures live in `prompts/`. Reviewer-facing scripts live in `scripts/`. Generated artifacts go under `outputs/` and are usually not source-controlled.

## Build, Test, and Development Commands
- `uv sync`: install runtime and dev dependencies into the local environment.
- `ruff format src tests scripts`: format Python sources.
- `ty check`: run static type checks across `src` and `tests`.
- `UV_CACHE_DIR=.uv-cache uv run pytest -q`: run the full test suite.
- `UV_CACHE_DIR=.uv-cache uv run python -m infenv solve --prompt "..." --seed 2`: exercise the CLI locally.
- `UV_CACHE_DIR=.uv-cache uv run python scripts/run_demo.py`: run the reviewer demo and write `outputs/demo/`.

Use `UV_CACHE_DIR=.uv-cache` in this repository to keep `uv` cache writes inside the workspace.

## Coding Style & Naming Conventions
Target Python 3.11. Use 4-space indentation, type hints, and short docstrings on public functions or models. Follow existing naming: `snake_case` for functions and modules, `PascalCase` for Pydantic models and runtime classes, concise imperative CLI verbs (`generate`, `solve`, `batch`). Keep edits schema-first and reuse existing modules before adding new abstractions.

## Testing Guidelines
Tests use `pytest`. Add focused tests next to the affected behavior and keep names in the `test_<behavior>.py` / `test_<scenario>()` pattern. When changing parsing, generation, validation, solver, verifier, or demo paths, add or update tests and finish with a full `pytest` run, not only a targeted subset.

## Commit & Pull Request Guidelines
Recent commits use short imperative summaries such as `Implement step 12 LLM parser adapter` and `Polish step 15 reviewer demo`. Keep that style: one clear action per commit. PRs should explain the user-visible change, list verification commands run, and include artifact paths or screenshots when renderer/demo output changed.

## Security & Configuration Tips
The LLM parser path is optional and gated by `INFENV_USE_LLM=1` plus `OPENAI_API_KEY`. Keep deterministic behavior as the default path. Do not commit secrets, local caches, or generated `outputs/` artifacts unless the change explicitly requires curated fixtures.

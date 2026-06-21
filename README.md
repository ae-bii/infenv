# InfEnv

InfEnv is an LLM-first harness for constructing and navigating playable 2D environments from text commands.

The flow is:

```text
prompt -> LLM planner -> TaskSpec -> MiniGrid env -> LLM navigator -> trace/frames/summary
```

MiniGrid is the game engine. InfEnv supplies the agent harness around it.

## Install

```bash
UV_CACHE_DIR=.uv-cache uv sync
UV_CACHE_DIR=.uv-cache uv sync --extra llm
```

## Quick Start

Show the CLI command guide:

```bash
UV_CACHE_DIR=.uv-cache uv run python -m infenv --help
```

Launch the interactive TUI explicitly:

```bash
UV_CACHE_DIR=.uv-cache uv run python -m infenv tui
```

Offline mock mode is intended for smoke tests and reviewer demos. It exercises the harness without making real LLM API calls:

```bash
UV_CACHE_DIR=.uv-cache uv run python -m infenv agent \
  --prompt "make a door key task with a locked red door, a red key, and a goal behind the door. Navigate to the goal." \
  --llm-provider mock \
  --save-dir outputs/mock_demo \
  --no-progress
```

OpenAI mode is the real LLM-backed path. It uses the configured OpenAI-compatible endpoint and fails fast if `OPENAI_API_KEY` is missing:

```bash
UV_CACHE_DIR=.uv-cache uv run python -m infenv agent \
  --prompt "make a door key task with a locked red door, a red key, and a goal behind the door. Navigate to the goal." \
  --save-dir outputs/llm_demo
```

## CLI

Primary command:

```bash
python -m infenv agent --prompt "..."
```

Other commands:

- `tui`
- `parse`
- `compile`
- `generate`
- `run`
- `replay`
- `batch`
- `validate-agent`
- `list-templates`
- `list-envs`

Notes:

- `python -m infenv` with no args prints CLI help instead of launching the TUI.
- Keyboard policy is currently disabled. Use `llm`, `mock`, `random`, `vision_stub`, or `replay`.

## Reviewer Demo

```bash
UV_CACHE_DIR=.uv-cache uv run python scripts/reviewer_demo.py --llm-provider mock --no-progress
```

This runs a small set of representative tasks, including a direct MiniGrid environment ID, and writes artifacts under `outputs/reviewer_demo/`.

## Artifacts

Each harness run writes a compact artifact bundle:

- `command.txt`
- `task_spec.json`
- `resolved_env_spec.json`
- `preview.png`
- `trace.json`
- `run_result.json`
- `summary.md`
- `frames/`

## Development

```bash
UV_CACHE_DIR=.uv-cache uv run pytest
UV_CACHE_DIR=.uv-cache uv run python -m infenv --help
UV_CACHE_DIR=.uv-cache uv run python -m infenv batch \
  --prompts prompts/challenge_prompts.yaml \
  --seeds 0 1 2 \
  --policy llm \
  --llm-provider mock \
  --save-dir outputs/batch_mock
```

## Environment

The repo recognizes the following environment variables:

- `OPENAI_API_KEY`
- `OPENAI_BASE_URL`
- `INFENV_PLANNER_MODEL`
- `INFENV_NAVIGATOR_MODEL`
- `UV_CACHE_DIR`
- `SDL_VIDEODRIVER`

For local runs inside Codex, `UV_CACHE_DIR=.uv-cache` keeps uv cache writes inside the workspace.

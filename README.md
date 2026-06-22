# InfEnv

> [!IMPORTANT]
> I only tested the LLM-backed paths with DeepSeek V4 Flash provided by Charm™ Hyper due to budget constraints.

This branch focuses on a 2D MiniGrid harness. The earlier implementation lives on `legacy/main`.

<table>
<tr>
<td align="center"><img src="assets/tui.png" alt="InfEnv TUI" width="560"></td>
<td align="center"><img src="assets/run.gif" alt="InfEnv run preview" width="480"></td>
</tr>
</table>

InfEnv is an LLM-first harness for constructing and navigating playable 2D environments from text commands.

The general flow is:

```text
prompt -> LLM planner -> TaskSpec -> MiniGrid env -> LLM navigator -> trace/frames/summary
```

MiniGrid is the game engine. InfEnv supplies the agent harness around it.

## Features

- Text-to-environment flow: prompt -> planner -> structured `TaskSpec` -> playable MiniGrid environment.
- LLM-driven navigation with run artifacts including traces, frames, summaries, and rendered previews.
- Interactive TUI plus scriptable CLI commands for generate, run, replay, and batch workflows.
- Custom MiniGrid scene synthesis for prompts that do not map cleanly to a stock environment.
- Support for explicit grid sizes such as `9x9` and `10x10`.
- Composable custom scenes for common mechanic combinations such as door/key + lava crossing or maze + lava crossing.
- Offline `mock` mode for smoke tests and reviewer demos.
- Separate RL demo scripts showing how to train and roll out an external SB3 policy on InfEnv-generated environments.

## Limitations

- This harness is MiniGrid-first and 2D-only. I did not add MiniWorld support.
- I did not add MiniWorld because it is a 3D environment family and I would not have had a reliable way to test prompt compilation, navigation behavior, and artifact quality there. Shipping an unverified 3D path would have been misleading.
- The LLM-backed path was only tested with DeepSeek V4 Flash through Charm Hyper, not across multiple model providers or model families.
- Parser can be a bit finicky at times.
- The current LLM policy consumes a text representation of environment state, not the actual rendered frame images. A future upgrade would be to use a multimodal model directly or add a vision encoder in front of the policy.
- Custom scene synthesis covers common MiniGrid-representable mechanics, not arbitrary game logic. Unsupported requests fail; they are not magically converted into a valid environment.
- The navigator is still network-bound in `openai` mode because it makes remote structured-output calls during execution.
- Prompt understanding is heuristic plus LLM planning, not a formal parser, so unusual phrasing can still produce suboptimal environment choices.
- RL support is demo-level integration around Gym-compatible environments and helper scripts, not a full built-in training stack inside the package.

## Install

```bash
uv sync --extra llm,rl
```

## Quick Start

Show the CLI command guide:

```bash
uv run python -m infenv --help
```

Launch the interactive TUI explicitly:

```bash
uv run python -m infenv tui
```

Offline mock mode is intended for smoke tests and reviewer demos. It exercises the harness without making real LLM API calls:

```bash
uv run python -m infenv agent \
  --prompt "make a door key task with a locked red door, a red key, and a goal behind the door. Navigate to the goal." \
  --llm-provider mock \
  --save-dir outputs/mock_demo \
  --no-progress
```

OpenAI mode is the real LLM-backed path. It uses the configured OpenAI-compatible endpoint and fails fast if `OPENAI_API_KEY` is missing:

```bash
uv run python -m infenv agent \
  --prompt "make a door key task with a locked red door, a red key, and a goal behind the door. Navigate to the goal." \
  --save-dir outputs/llm_demo
```

If you just want to inspect what the example commands produce, the generated artifacts are already in the repo under `outputs/mock_demo/`, `outputs/llm_demo/`, and `outputs/batched_llm/`.

The configuration used for the live LLM-backed runs in this repo was:

```env
INFENV_LLM_MODEL=deepseek-v4-flash
OPENAI_BASE_URL=https://hyper.charm.land/v1/
OPENAI_TIMEOUT_SECONDS=120
```

## CLI

Primary command:

```bash
python -m infenv agent --prompt "..."
```

Other commands:

- `tui`
- `generate`
- `generate-batch`
- `run`
- `replay`
- `batch`
- `list-templates`
- `list-envs`

Notes:

- `python -m infenv` with no args prints CLI help instead of launching the TUI.
- `batch` accepts non-interactive policies only: `llm`, `mock`, `random`, and `pixel_stub`. `vision_stub` and `controller_stub` remain aliases.
- Keyboard play uses a separate pygame window. Use it locally with `run --policy keyboard`.

Dev commands:

- `parse-command`
- `compile`
- `validate-agent`

## Reviewer Demo

```bash
uv run python scripts/reviewer_demo.py --llm-provider mock --no-progress
```

This runs a small set of representative tasks, including a direct MiniGrid environment ID, and writes artifacts under `outputs/reviewer_demo/`.

## Workflow

Typical TUI flow:

1. `python -m infenv tui`
2. `/generate ...` to build a MiniGrid scene
3. `/run llm`, `/run mock`, `/run random`, or `/run keyboard`
4. `/stop` to cancel a running policy

Keyboard play example:

```bash
uv run python -m infenv run \
  --env-id MiniGrid-FourRooms-v0 \
  --policy keyboard \
  --save-dir outputs/fourrooms_keyboard
```

Batch generation example:

```bash
uv run python -m infenv generate-batch \
  --prompts prompts/challenge_prompts.yaml \
  --seeds 0 1 2 \
  --llm-provider mock \
  --save-dir outputs/generated_batch \
  --no-progress
```

## Environments

InfEnv prefers a stock MiniGrid template when the prompt is an exact fit. Otherwise it synthesizes a custom MiniGrid scene and keeps the requested mechanics when they are representable.

Common stock templates include:

- `door_key`
- `crossing` / `lava_gap`
- `fetch`
- `memory`
- `empty`
- `four_rooms`
- `dynamic_obstacles`
- `unlock`

Custom scenes are supported for:

- locked door + key progression
- lava crossings
- obstructed maze layouts
- fetch / target-object tasks
- composed scenes such as `door_key + lava_crossing`, `door_key + maze`, `lava_crossing + maze`, and `fetch + obstacles`

You can also request explicit grid sizes in the prompt, such as `9x9` or `10x10`. When the prompt asks for a size that stock MiniGrid does not match exactly, InfEnv synthesizes a custom scene at the requested dimensions instead of silently switching to an unrelated layout.

If a requested mechanic is not representable in MiniGrid, the compiler fails clearly rather than dropping features.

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
uv run pytest
uv run python -m infenv --help
uv run python -m infenv batch \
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
- `INFENV_LLM_PROVIDER`
- `OPENAI_TIMEOUT_SECONDS`
- `INFENV_LLM_MODEL`
- `INFENV_PLANNER_MODEL`
- `INFENV_NAVIGATOR_MODEL`
- `INFENV_PLANNER_TIMEOUT_SECONDS`
- `INFENV_NAVIGATOR_TIMEOUT_SECONDS`
- `INFENV_PLANNER_MAX_ATTEMPTS`
- `INFENV_NAVIGATOR_MAX_ATTEMPTS`
- `INFENV_NO_PROGRESS`
- `UV_CACHE_DIR`
- `SDL_VIDEODRIVER`

## RL Demo

Want to train a separate RL agent on InfEnv environments? See [`scripts/sb3_train_demo.py`](scripts/sb3_train_demo.py) for a small SB3 PPO example, and [`scripts/run_sb3_rollout.py`](scripts/run_sb3_rollout.py) for running a trained checkpoint back through InfEnv.

Example:

```bash
uv run --extra rl python scripts/sb3_train_demo.py \
  --prompt "Create 8x8 environment with a lava crossing where the agent must cross safely and reach the goal." \
  --seeds 0 1 2 3 4 \
  --timesteps 1000000 \
  --save-dir outputs/sb3_demo
```

Render the trained policy back through the saved environment spec:

```bash
uv run --extra rl python scripts/run_sb3_rollout.py \
  --resolved-env-spec outputs/sb3_demo/compiled_specs/seed_0/resolved_env_spec.json \
  --sb3-model outputs/sb3_demo/model.zip \
  --render-live \
  --save-dir outputs/sb3_run
```

Or generate the environment from a prompt and run the trained policy in one command:

```bash
uv run --extra rl python scripts/run_sb3_rollout.py \
  --prompt "Create 8x8 environment with a lava crossing where the agent must cross safely and reach the goal." \
  --llm-provider mock \
  --sb3-model outputs/sb3_demo/model.zip \
  --render-live \
  --save-dir outputs/sb3_run
```

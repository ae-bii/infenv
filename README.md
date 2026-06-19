# InfEnv

**Text-to-playable environment generation with swappable policy attachment.**

InfEnv is a small 2D agent harness for environment generation. It accepts natural-language commands, compiles them into validated playable environments, exposes those environments through a standard `reset` / `step` / `render` runtime, and lets different policies act inside the same generated world.

The important design choice is separation:

```text
language prompt -> SceneSpec -> validated runtime -> attached policy -> trace/rewards/verifier
```

The generator creates the world. The policy does not know or care how the world was generated.

---

## What this repo demonstrates

InfEnv can:

- parse prompts like “make a two-room warehouse with a red locked door, a red key, and a can on a table”;
- generate a concrete 2D `SceneSpec` JSON;
- validate geometry, reachability, keys/doors, and goal correctness;
- render a playable Pygame environment;
- solve generated tasks with a symbolic planner;
- expose generated worlds through a policy-attachable `InfEnv` API;
- run random, scripted, replay, LLM, keyboard, and RGB vision-stub policies;
- record traces with actions, rewards, new events, verifier events, success, and timeout state;
- replay saved traces against saved scenes;
- batch-evaluate prompt/seed grids.

This is intentionally a constrained 2D harness rather than a large game engine. The goal is to make the full environment-generation loop inspectable, deterministic, and easy to run.

---

## Install

Requires Python 3.11+.

```bash
uv sync
```

The repo includes a local `.env` template in the project root. Load it before
running commands with:

```bash
set -a; source .env; set +a
```

The template covers `INFENV_USE_LLM`, `INFENV_LLM_MODEL`, and editable entries
for `OPENAI_API_KEY`, `OPENAI_BASE_URL` for OpenAI-compatible API roots,
`OPENAI_TIMEOUT_SECONDS`, `SDL_VIDEODRIVER`, and `UV_CACHE_DIR`.

In sandboxed coding-agent environments, this form avoids cache permission issues:

```bash
UV_CACHE_DIR=.uv-cache uv sync
```

Optional OpenAI-backed LLM generation/policies:

```bash
UV_CACHE_DIR=.uv-cache uv sync --extra llm
```

Offline mode works without any API keys. The default LLM provider is `mock`, which falls back to deterministic generation/policies for reproducible tests.

---

## Fastest reviewer demo

Run one command:

```bash
UV_CACHE_DIR=.uv-cache uv run python scripts/reviewer_demo.py
```

This performs the full flow:

1. generate a scene from natural language;
2. validate the generated `SceneSpec`;
3. save a JSON spec and preview image;
4. run a scripted policy from the original prompt;
5. reload the saved scene and run the scripted policy again;
6. run an RGB `vision_stub` policy against the same saved scene;
7. replay the scripted trace;
8. write traces, frames, and summary artifacts.

Expected artifact directory:

```text
outputs/reviewer_demo/
  spec.json
  scene_spec.json
  preview.png
  summary.json
  scripted_from_prompt/trace.json
  scripted_from_scene/trace.json
  vision_stub/trace.json
  vision_stub/frames/
  replay/trace.json
  replay/frames/
```

The vision stub is intentionally not a smart policy. It demonstrates the RGB/controller attachment surface. It may time out cleanly.

---

## Manual walkthrough

### 1. Generate an environment from text

```bash
UV_CACHE_DIR=.uv-cache uv run python -m infenv generate \
  --prompt "make a two-room warehouse with a red locked door, a red key in the first room, and a can on a table in the second room. Goal: pick up the can." \
  --seed 2 \
  --render \
  --save-dir outputs/demo
```

Outputs:

```text
outputs/demo/spec.json
outputs/demo/preview.png
```

`spec.json` is the generated environment. `preview.png` is a static image of the generated world.

### 2. Validate the scene

```bash
UV_CACHE_DIR=.uv-cache uv run python -m infenv validate outputs/demo/spec.json
```

The validator checks bounds, collisions, reachability, locked-door/key constraints, and goal validity.

### 3. Attach a scripted policy to the saved scene

```bash
UV_CACHE_DIR=.uv-cache uv run python -m infenv run \
  --scene outputs/demo/spec.json \
  --policy scripted \
  --obs-mode symbolic \
  --save-dir outputs/scripted_demo \
  --json
```

This proves the generated world can be solved through the standard runtime API.

Outputs:

```text
outputs/scripted_demo/scene_spec.json
outputs/scripted_demo/trace.json
```

### 4. Attach an RGB/controller-style policy stub

```bash
UV_CACHE_DIR=.uv-cache uv run python -m infenv run \
  --scene outputs/demo/spec.json \
  --policy vision_stub \
  --obs-mode rgb \
  --save-frames \
  --save-dir outputs/vision_demo
```

This demonstrates where a future vision policy would attach. The policy receives rendered RGB frames and returns controller-style actions that are converted into grid actions.

Outputs:

```text
outputs/vision_demo/trace.json
outputs/vision_demo/frames/
```

### 5. Replay a saved trace

```bash
UV_CACHE_DIR=.uv-cache uv run python -m infenv replay \
  --scene outputs/demo/spec.json \
  --trace outputs/scripted_demo/trace.json \
  --render
```

Replay verifies that traces are reproducible against saved environments.

---

## Play manually

```bash
UV_CACHE_DIR=.uv-cache uv run python -m infenv play \
  --prompt "make a two-room warehouse with a red locked door, a red key in the first room, and a can on a table in the second room. Goal: pick up the can." \
  --seed 2
```

Controls:

```text
WASD / arrow keys  move
E                  toggle/open/unlock
Space              pickup
Q                  drop
R                  reset
Esc                quit
```

---

## Core architecture

```text
Natural language prompt
  ↓
Parser or LLM generator
  ↓
SceneRequest or direct SceneSpec
  ↓
Procedural generator / repair loop
  ↓
SceneSpec JSON
  ↓
Validator
  ↓
InfEnv runtime: reset / step / render / close
  ↓
PolicyRunner
  ↓
Policy: scripted / random / replay / LLM / keyboard / RGB vision stub
  ↓
Trace + rewards + verifier events
```

The key boundary is `SceneSpec`. Once a scene exists, any policy attaches through the same runtime API:

```python
obs, info = env.reset()
action = policy.act(obs)
obs, reward, terminated, truncated, info = env.step(action)
frame = env.render("rgb_array")
```

---

## Policy attachment

Policies implement a minimal interface:

```python
class Policy:
    def reset(self, task: dict) -> None:
        ...

    def act(self, obs):
        ...
```

Available policies:

| Policy | Observation mode | Purpose |
| --- | --- | --- |
| `scripted` | `symbolic` | Oracle planner/BFS solver for proving generated tasks are solvable. |
| `random` | any | Smoke test for the environment loop and termination. |
| `replay` | `symbolic` | Replays a saved `trace.json`. |
| `llm` | `symbolic` or `local_symbolic` | Converts text observations into one action. Defaults to `mock`. |
| `keyboard` | stdin | Manual policy through the policy runner. |
| `vision_stub` | `rgb` | Placeholder for RGB/controller policy attachment. |

The `vision_stub` is deliberately simple. It exists to show the interface a real frame-based controller policy would use:

```text
RGB frame -> Controller2DAction -> GridAction -> env.step(...)
```

Controller-style actions are supported through adapters such as `Controller2DAction` and a `Controller3DAction` stub, so the current 2D runtime can demonstrate the same attachment pattern that a future 3D backend would use.

---

## Observation modes

`InfEnv` supports several policy-facing observation modes:

| Mode | Description |
| --- | --- |
| `symbolic` | Full structured state: agent position, inventory, objects, doors, goal, events. |
| `local_symbolic` | Symbolic state filtered to a local radius around the agent. |
| `grid` | Tensor representation with channels for blocked cells, floor, agent, door states, keys, pickup objects, tables, and goals. |
| `rgb` | Rendered RGB frame as a NumPy array. |
| `multimodal` | Goal text + local symbolic observation + RGB frame. |

Example:

```bash
UV_CACHE_DIR=.uv-cache uv run python -m infenv run \
  --scene outputs/demo/spec.json \
  --policy random \
  --obs-mode grid \
  --max-steps 100
```

---

## Trace format

Policy runs write `trace.json`. Each step records the action, reward, state summary, and event signals.

A typical step contains:

```json
{
  "step": 12,
  "action": "pickup",
  "reward": 1.0,
  "new_events": ["picked_up:can_1", "goal_success"],
  "events": ["moved:right", "picked_up:key_red", "unlocked:door_red", "picked_up:can_1", "goal_success"],
  "verifier_events": ["entered_room:room_2", "goal_success"],
  "new_verifier_events": ["goal_success"],
  "success": true,
  "agent_position": [18, 7],
  "inventory": ["key_red", "can_1"],
  "terminated": true,
  "truncated": false
}
```

Reward modes:

| Mode | Meaning |
| --- | --- |
| `sparse` | `+1` only on goal success. |
| `dense` | Small process rewards for useful events such as key pickup, unlock, entering goal room, and final success. |
| `event` | Dictionary of event components useful for debugging or reward-model experiments. |

---

## LLM generation and LLM policy modes

InfEnv is offline-first, but includes optional LLM hooks.

### Request-level LLM generation

```bash
OPENAI_API_KEY=... UV_CACHE_DIR=.uv-cache uv run python -m infenv generate \
  --generator llm \
  --llm-provider openai \
  --prompt "make a maze with a blue key, locked blue door, and goal tile behind the door" \
  --seed 2 \
  --render \
  --save-dir outputs/llm_request
```

This mode uses an LLM to produce a structured scene request, then compiles it with the deterministic generator.

### Direct SceneSpec LLM generation

```bash
OPENAI_API_KEY=... UV_CACHE_DIR=.uv-cache uv run python -m infenv generate \
  --generator llm-spec \
  --llm-provider openai \
  --prompt "make a maze with a blue key, locked blue door, and goal tile behind the door" \
  --seed 2 \
  --render \
  --save-dir outputs/llm_spec
```

This mode asks the LLM for a full `SceneSpec` JSON, then sends it through validation and repair.

For offline tests, use mock mode:

```bash
UV_CACHE_DIR=.uv-cache uv run python -m infenv generate \
  --generator llm-spec \
  --llm-provider mock \
  --prompt "make a maze with a blue key, locked blue door, and goal tile behind the door" \
  --seed 2 \
  --render \
  --save-dir outputs/llm_spec_mock
```

### LLM policy

```bash
OPENAI_API_KEY=... UV_CACHE_DIR=.uv-cache uv run python -m infenv run \
  --scene outputs/demo/spec.json \
  --policy llm \
  --llm-provider openai \
  --obs-mode local_symbolic \
  --obs-radius 5 \
  --max-steps 100
```

The LLM policy receives goal text, visible state, inventory, and valid actions, then returns exactly one action.

---

## Batch evaluation

Run a prompt/seed grid:

```bash
UV_CACHE_DIR=.uv-cache uv run python -m infenv batch \
  --prompts prompts/demo_prompts.yaml \
  --seeds 0 1 2
```

With policy evaluation:

```bash
UV_CACHE_DIR=.uv-cache uv run python -m infenv batch \
  --prompts prompts/demo_prompts.yaml \
  --seeds 0 1 2 \
  --policy scripted \
  --obs-mode symbolic \
  --save-dir outputs/batch_scripted
```

Batch outputs include:

```text
results.json
summary.md
screenshots/
specs/
traces/
validator_reports/
```

Metrics include generation success rate, validation success rate, solve success rate, policy success rate, average steps, average reward, timeout rate, and failure reasons.

---

## MiniGrid-style generation

InfEnv does not clone MiniGrid, but it adopts the same design idea: small gridworld primitives plus many configurable task templates.

List the registered templates:

```bash
UV_CACHE_DIR=.uv-cache uv run python -m infenv list-templates
```

Generate a named template directly:

```bash
UV_CACHE_DIR=.uv-cache uv run python -m infenv generate \
  --template door_key \
  --difficulty 3 \
  --seed 0 \
  --render \
  --save-dir outputs/doorkey
```

Generate from a prompt and keep the template system in the loop:

```bash
UV_CACHE_DIR=.uv-cache uv run python -m infenv generate \
  --prompt "put the red ball next to the blue box" \
  --seed 0 \
  --render \
  --save-dir outputs/putnear
```

Batch-evaluate the MiniGrid-style prompt set with a scripted policy:

```bash
UV_CACHE_DIR=.uv-cache uv run python -m infenv batch \
  --prompts prompts/minigrid_style_prompts.yaml \
  --seeds 0 1 2 \
  --policy scripted \
  --save-dir outputs/minigrid_batch
```

---

## Record a small dataset

```bash
UV_CACHE_DIR=.uv-cache uv run python -m infenv record \
  --prompt "make a two-room warehouse with a red locked door, a red key in the first room, and a can on a table in the second room. Goal: pick up the can." \
  --policy scripted \
  --episodes 5 \
  --seed 2 \
  --save-dir outputs/dataset
```

Each episode stores:

```text
episode_0000/
  scene_spec.json
  trace.json
  events.json
  summary.json
```

---

## Supported prompt features

The deterministic parser/generator supports a constrained set of mechanics:

- world families: rooms, maze, warehouse;
- template families: empty, door_key, unlock, unlock_pickup, blocked_unlock_pickup, key_corridor, locked_room, four_rooms, multi_room, goto_object, goto_door, fetch, put_near, red_blue_door, lava_gap, crossing, dynamic_obstacles, memory, playground;
- themes: warehouse, apartment, lab, office;
- room counts and basic difficulty hints;
- colored keys and locked doors;
- objects: key, table, can/cup, box, goal, switch;
- goals: pickup, reach-goal, unlock-door, goto-object, goto-position, place-object.

Example prompts:

```text
make a two-room warehouse with a red locked door, a red key in the first room, and a can on a table in the second room. Goal: pick up the can.

generate a maze with a blue key, a locked blue door, and a goal tile behind the door.

make a small apartment where the agent must pick up a cup from a table.

create a three-room lab with a green key, locked green door, and a box that must be moved to a goal tile.
```

Unsupported or ambiguous language falls back to sensible defaults rather than arbitrary generation.

---

## Testing

```bash
UV_CACHE_DIR=.uv-cache uv run pytest
```

The tests cover schema parsing, prompt parsing, generation, validation, world dynamics, solver behavior, renderer smoke tests, policies, replay, rewards, repair, CLI policy commands, batch evaluation, and the reviewer demo.

---

## Project layout

```text
src/infenv/
  schema.py              SceneSpec and core data models
  parser.py              deterministic + optional LLM prompt parsing
  generator.py           procedural scene generation
  generators/            deterministic, LLM-request, and LLM-spec generators
  validator.py           schema/geometry/connectivity/objective checks
  world.py               mutable gridworld runtime
  env.py                 Gymnasium-style policy-attachable wrapper
  actions.py             GridAction and controller adapters
  observations.py        symbolic/grid/RGB/multimodal observations
  rewards.py             sparse/dense/event reward modes
  verifier.py            code-defined goal verification
  policies/              random/scripted/replay/LLM/keyboard/vision-stub policies
  runner.py              policy execution and trace writing
  renderer.py            Pygame rendering and playable mode
  batch.py               prompt/seed batch evaluation
  reviewer_demo.py       full reviewer-facing demo

scripts/
  reviewer_demo.py       one-command final demo
  demo_policy_attachment.py

prompts/
  demo_prompts.yaml
```

---

## Limitations

InfEnv is a 2D gridworld harness, not a full physics simulator. The symbolic planner is an oracle-style solver, not a learned policy. The vision policy is a stub that demonstrates the RGB/controller interface rather than solving from pixels. Prompt coverage is intentionally constrained so generated scenes remain valid, solvable, and inspectable.

---

## Path to 3D

The transferable artifact is the split between `SceneSpec`, validation, runtime, policy attachment, and verification. A future backend could compile the same intermediate scene representation into Godot, MiniWorld, or another 3D environment while keeping the policy runner and verifier structure aligned.

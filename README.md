# InfEnv: Text-to-Playable 2D Environment Harness

## What it is
InfEnv is a small text-to-environment compiler for 2D task worlds. A prompt such as "make a two-room warehouse with a red locked door, a red key, and a can on a table" is parsed into a structured scene request, compiled into a concrete world, validated, rendered, solved, and checked by a code-defined verifier.

## Why this design
The project is schema-first on purpose. Text parsing is separated from generation, generation is separated from runtime, and success is defined by code rather than by model narration. That keeps the system testable, makes failures local and inspectable, and leaves a clean intermediate representation that can target richer backends later.

## Install
```bash
uv sync
```

## Quick demos
```bash
UV_CACHE_DIR=.uv-cache uv run python -m infenv generate --prompt "make a two-room warehouse with a red locked door, a red key in the first room, and a can on a table in the second room. Goal: pick up the can." --seed 2
```

```bash
UV_CACHE_DIR=.uv-cache uv run python -m infenv solve --prompt "make a two-room warehouse with a red locked door, a red key in the first room, and a can on a table in the second room. Goal: pick up the can." --seed 2
```

```bash
UV_CACHE_DIR=.uv-cache uv run python -m infenv batch --prompts prompts/demo_prompts.yaml --seeds 0 1 2
```

```bash
UV_CACHE_DIR=.uv-cache uv run python scripts/demo_policy_attachment.py
```

## Supported prompt features
Rooms, room counts, mazes, warehouse/apartment/lab themes, colored keys, locked doors, cans/cups, boxes, tables, goal tiles/zones, pickup goals, place-object goals, unlock-door goals, and reach-goal tasks.

## Architecture
```text
Prompt
  ↓
Parser
  ↓
SceneRequest
  ↓
Procedural Generator
  ↓
SceneSpec JSON
  ↓
Validator ── fail report
  ↓
World Runtime ── Pygame Renderer
  ↓
Agent Solver
  ↓
Verifier + Trace
```

## Evaluation
Batch mode runs prompt/seed grids and writes `results.json`, `summary.md`, screenshots, specs, and traces under `outputs/batch_<timestamp>/`. Reported metrics include `num_prompts`, `num_worlds`, parse success rate, validation success rate, solve success rate, average steps, and failure reasons.

## Policy attachment
InfEnv separates environment generation from policy execution.

The generation agent converts natural language into a validated `SceneSpec`. Once compiled, that `SceneSpec` becomes an `InfEnv` runtime exposing:

- `reset()`
- `step(action)`
- `render(mode)`
- `close()`

Policies attach only to this runtime interface. They receive observations and return actions. The same generated scene can be controlled by:

- a human keyboard player
- a symbolic planner
- a random policy
- an LLM policy using text observations
- a vision policy using RGB frames
- a future 3D controller policy

For compatibility with controller-style policies, InfEnv includes adapters that map 2D controller outputs to grid actions. In a future 3D backend, the same policy runner can pass rendered frames to a mounted policy and apply controller-style actions such as move forward, move backward, move left, move right, mouse delta X, and mouse delta Y.

```text
Prompt
  ↓
Scene Generator / LLM
  ↓
SceneSpec JSON
  ↓
Validator
  ↓
InfEnv Runtime: reset / step / render
  ↓
PolicyRunner
  ↓
Policy: human / scripted / LLM / vision / replay
  ↓
Verifier + rewards + trace
```

## Limitations
This is a 2D gridworld harness, not a physics simulator. The parser is mostly deterministic with an optional LLM adapter. The solver is symbolic BFS rather than a learned policy. Prompt coverage is intentionally narrow and constrained to supported mechanics.

## Path to 3D
The important artifact here is `SceneSpec`, not the current renderer. The same intermediate scene representation can compile to a 3D runtime later, such as Godot, MiniWorld, or another embodied environment backend, while keeping parsing, validation, solving, and verification logic aligned.

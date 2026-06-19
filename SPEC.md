
# Coding Agent Build Plan: Infinite 2D Environment Generation Harness

## Goal

Build a Python-based 2D agent harness that accepts text commands, generates playable environments, lets a human play them, and includes an automated agent that can solve simple generated tasks.

The core loop should be:

```text
text command
→ structured scene spec
→ validator
→ generated 2D world
→ playable Pygame runtime
→ symbolic/navigation agent
→ verifier + logs
```

The submission should be easy to run from the command line and easy for reviewers to understand quickly.

---

## Final demo target

The reviewer should be able to run commands like:

```bash
python -m infenv play --prompt "make a two-room warehouse with a red locked door, a red key in the first room, and a can on a table in the second room. Goal: pick up the can."
```

```bash
python -m infenv solve --prompt "generate a maze with three rooms, a blue key, a locked blue door, and a goal tile behind the door."
```

```bash
python -m infenv batch --prompts prompts/demo_prompts.yaml --seeds 0 1 2 3 4
```

The output should include a playable window, generated JSON spec, screenshots, an action trace, and verifier results.

---

# Step 1: Create the repo structure

Build this structure:

```text
infenv/
  README.md
  pyproject.toml
  requirements.txt

  src/infenv/
    __init__.py
    cli.py
    schema.py
    parser.py
    generator.py
    validator.py
    world.py
    renderer.py
    agent.py
    verifier.py
    batch.py
    examples.py
    utils.py

  prompts/
    demo_prompts.yaml

  outputs/
    .gitkeep

  tests/
    test_parser.py
    test_validator.py
    test_agent.py
    test_verifier.py
```

Use Python 3.11+.

Dependencies:

```txt
pygame
pydantic
pyyaml
numpy
rich
pytest
```

Do not require external LLM APIs for the MVP. Add an optional LLM parser later, but the harness must work offline with a deterministic parser.

---

# Step 2: Define the scene schema

In `schema.py`, define Pydantic models for the intermediate representation.

The scene spec should look like this:

```json
{
  "name": "two_room_key_door_can",
  "seed": 42,
  "width": 24,
  "height": 16,
  "theme": "warehouse",
  "rooms": [
    {"id": "room_a", "rect": [1, 1, 10, 14]},
    {"id": "room_b", "rect": [13, 1, 10, 14]}
  ],
  "doors": [
    {
      "id": "door_red",
      "position": [12, 8],
      "color": "red",
      "locked": true,
      "connects": ["room_a", "room_b"]
    }
  ],
  "objects": [
    {"id": "key_red", "type": "key", "color": "red", "position": [4, 8]},
    {"id": "table_1", "type": "table", "position": [18, 7]},
    {"id": "can_1", "type": "can", "position": [18, 7], "on": "table_1", "pickup": true}
  ],
  "agent": {
    "position": [3, 8],
    "inventory": []
  },
  "goal": {
    "type": "pickup",
    "target": "can_1"
  }
}
```

Support these entity types first:

```text
wall
floor
door
key
table
can
box
goal
switch
```

Support these goal types first:

```text
goto_object
goto_position
pickup
unlock_door
place_object
reach_goal
```

Add enums/constants for valid colors:

```text
red, blue, green, yellow
```

Acceptance criteria:

```bash
pytest tests/test_schema.py
```

should verify that valid specs parse and invalid specs fail clearly.

---

# Step 3: Build the deterministic text parser

In `parser.py`, implement:

```python
def parse_prompt(prompt: str, seed: int = 0) -> SceneRequest:
    ...
```

The parser should extract:

```text
world family: rooms, maze, warehouse, platform-lite
number of rooms
locked doors
keys and colors
objects
goal
theme
difficulty
```

Start with keyword/regex parsing. Examples:

```text
"two-room" → num_rooms = 2
"three rooms" → num_rooms = 3
"red locked door" → locked door, color red
"red key" → key, color red
"can on a table" → table + can object
"goal: pick up the can" → pickup goal
"maze" → maze layout family
"warehouse" → theme warehouse
```

Create a simple internal request model:

```python
class SceneRequest(BaseModel):
    family: Literal["rooms", "maze", "warehouse"]
    width: int = 24
    height: int = 16
    num_rooms: int = 2
    locked_doors: list[DoorRequest]
    objects: list[ObjectRequest]
    goal: GoalRequest
    theme: str = "default"
    difficulty: int = 1
    seed: int
```

Important: the parser does not need to understand everything. If the prompt is ambiguous, make a sensible default rather than failing.

Examples to support:

```text
make a two-room warehouse with a red locked door, a red key in the first room, and a can on a table in the second room. Goal: pick up the can.

generate a maze with a blue key, a locked blue door, and a goal tile behind the door.

make a small apartment where the agent must pick up a cup from a table.

create a three-room lab with a green key, locked green door, and a box that must be moved to a goal tile.
```

Acceptance criteria:

```bash
python -m infenv parse --prompt "two-room warehouse with red locked door and red key"
```

prints a structured request as JSON.

---

# Step 4: Implement procedural generators

In `generator.py`, implement:

```python
def generate_scene(request: SceneRequest) -> SceneSpec:
    ...
```

Support three world families.

## Family 1: room graph

Use this for most demos.

Generate rectangular rooms connected by doors. For MVP:

```text
2 rooms side by side
3 rooms in a chain
4 rooms in a 2x2 grid
```

Place:

```text
agent in first room
keys before locked doors
target objects after locked doors
goal tile/object in final room
```

Guarantee that if there is a locked door, the matching key is reachable before it.

## Family 2: maze

Generate a simple maze using DFS/backtracking or randomized Prim.

Then place:

```text
agent at start
key on reachable branch
locked door on main path
goal behind locked door
```

Keep it grid-based. No complex physics yet.

## Family 3: warehouse

Generate open room with shelves/walls as obstacles.

Place:

```text
tables
cans
boxes
goal zones
```

Useful for pickup/place tasks.

Acceptance criteria:

```bash
python -m infenv generate --prompt "two-room warehouse with red key and red locked door and can on table" --seed 3
```

writes:

```text
outputs/latest/spec.json
outputs/latest/preview.png
```

---

# Step 5: Build validators

In `validator.py`, implement:

```python
def validate_scene(spec: SceneSpec) -> ValidationReport:
    ...
```

Validators should check:

### Schema validation

Already handled by Pydantic, but expose it in the report.

### Bounds validation

Every object position must be inside the map.

### Collision validation

No two solid objects overlap illegally.

Allowed overlaps:

```text
can on table
agent on floor
goal on floor
```

Illegal overlaps:

```text
wall + key
wall + agent
door + table
two doors same tile
```

### Connectivity validation

Use BFS over the grid.

Check:

```text
agent can reach every required key
agent can reach locked door after key
agent can reach goal after unlocking required door
```

### Objective validation

Check that the goal target exists and has the right affordance.

Examples:

```text
pickup goal target must have pickup=true
unlock_door target must be a door
place_object must include object and target
```

Acceptance criteria:

```bash
python -m infenv validate outputs/latest/spec.json
```

returns:

```text
VALID
Reachability: passed
Objective: passed
```

If invalid, print exact failure reasons.

---

# Step 6: Implement the world runtime

In `world.py`, implement a gridworld simulation.

Actions:

```python
class Action(Enum):
    UP = "up"
    DOWN = "down"
    LEFT = "left"
    RIGHT = "right"
    PICKUP = "pickup"
    DROP = "drop"
    TOGGLE = "toggle"
    WAIT = "wait"
```

World state should track:

```text
agent position
inventory
door open/locked state
object positions
picked-up objects
event log
step count
done
success
```

Movement rules:

```text
Agent can move onto floor, open door, goal tile.
Agent cannot move through wall.
Agent cannot move through locked door.
Agent can unlock a locked door with matching key via TOGGLE when adjacent.
Agent can pick up pickupable object if standing on it or adjacent to it.
Agent can pick up can from table if adjacent to table/can.
```

Expose:

```python
obs = world.observe()
world.step(Action.UP)
world.render_ascii()
```

Observation should include both:

```text
symbolic state for solver
grid state for renderer
```

Acceptance criteria:

```bash
python -m infenv simulate --prompt "two-room warehouse with red key and locked red door and can on table" --actions "right,right,pickup,toggle"
```

prints step-by-step state.

---

# Step 7: Build the Pygame renderer and playable mode

In `renderer.py`, build a simple Pygame renderer.

Use colored rectangles and labels. Do not depend on external art assets.

Tile size:

```python
TILE = 32
```

Render:

```text
walls: dark blocks
floor: light tiles
agent: circle or triangle
keys: small colored key glyph
doors: colored rectangles, open/closed state
tables: brown rectangle
cans: small gray circle
goal: outlined tile
```

Keyboard controls:

```text
WASD / arrow keys: move
E: toggle/open/unlock
Space: pickup
Q: drop
R: reset
Esc: quit
```

Overlay text:

```text
prompt
goal
inventory
step count
last event
success/failure
```

Acceptance criteria:

```bash
python -m infenv play --prompt "make a two-room warehouse with a red locked door, red key, and can on table. Goal: pick up the can."
```

opens a playable window.

---

# Step 8: Implement the automated solving agent

In `agent.py`, implement a symbolic planner plus low-level controller.

Do not use an LLM for the solver. Make it reliable.

Planner behavior:

For `pickup` goal:

```text
1. If target is behind locked door:
   a. find required key
   b. path to key
   c. pickup key
   d. path to door
   e. toggle door
2. path to target object
3. pickup target
```

For `reach_goal`:

```text
1. collect required keys
2. unlock required doors
3. path to goal tile
```

For `unlock_door`:

```text
1. find matching key
2. pickup key
3. path adjacent to door
4. toggle door
```

Use BFS/A* over grid. State should include door locked/open status and inventory.

Implement:

```python
def solve_scene(spec: SceneSpec, max_steps: int = 500) -> SolveResult:
    ...
```

`SolveResult` should include:

```text
success: bool
actions: list[str]
events: list[str]
steps: int
failure_reason: optional str
```

Acceptance criteria:

```bash
python -m infenv solve --prompt "two-room warehouse with red locked door, red key, and can on table. Goal: pick up the can."
```

should print something like:

```text
SUCCESS in 37 steps
Events:
- picked_up:key_red
- unlocked:door_red
- opened:door_red
- picked_up:can_1
Verifier: passed
```

Add optional visual replay:

```bash
python -m infenv solve --prompt "..." --render
```

---

# Step 9: Implement verifier and event hooks

In `verifier.py`, implement code-defined success checks.

```python
def verify(world: World, goal: GoalSpec) -> VerificationResult:
    ...
```

Goal checks:

```text
pickup: target object is in inventory or marked picked_up
goto_object: agent adjacent/on target object
goto_position: agent position == target position
unlock_door: target door locked=False
reach_goal: agent on goal tile
place_object: object position == target position or object.on == target
```

Also add process rewards/events:

```text
entered_room:<room_id>
picked_up:<object_id>
unlocked:<door_id>
opened:<door_id>
reached:<object_id>
placed:<object_id>:<target_id>
goal_success
```

This supports code-level objectives and reward model training.

Acceptance criteria:

```bash
python -m infenv solve --prompt "..." --json
```

returns a JSON result like:

```json
{
  "success": true,
  "steps": 37,
  "goal": {"type": "pickup", "target": "can_1"},
  "events": [
    "picked_up:key_red",
    "unlocked:door_red",
    "opened:door_red",
    "picked_up:can_1",
    "goal_success"
  ]
}
```

---

# Step 10: Add batch evaluation mode

In `batch.py`, implement:

```bash
python -m infenv batch --prompts prompts/demo_prompts.yaml --seeds 0 1 2 3 4
```

`prompts/demo_prompts.yaml`:

```yaml
- name: two_room_key_can
  prompt: "make a two-room warehouse with a red locked door, a red key in the first room, and a can on a table in the second room. Goal: pick up the can."

- name: blue_maze_goal
  prompt: "generate a maze with a blue key, a locked blue door, and a goal tile behind the door."

- name: three_room_lab
  prompt: "create a three-room lab with a green key, a locked green door, and a box behind the door. Goal: pick up the box."

- name: apartment_cup
  prompt: "make a small apartment with a cup on a table. Goal: pick up the cup."

- name: warehouse_place_box
  prompt: "make a warehouse with a box and a yellow goal zone. Goal: place the box on the goal zone."
```

Batch mode should output:

```text
outputs/batch_<timestamp>/
  results.json
  summary.md
  screenshots/
  specs/
  traces/
```

Metrics:

```text
num_prompts
num_worlds
parse_success_rate
validation_success_rate
solve_success_rate
average_steps
failure_reasons
```

Acceptance criteria:

```bash
python -m infenv batch --prompts prompts/demo_prompts.yaml --seeds 0 1 2
```

prints a summary table.

---

# Step 11: Add CLI

In `cli.py`, support these commands:

```bash
python -m infenv parse --prompt "..."
python -m infenv generate --prompt "..." --seed 0
python -m infenv validate outputs/latest/spec.json
python -m infenv play --prompt "..." --seed 0
python -m infenv solve --prompt "..." --seed 0
python -m infenv batch --prompts prompts/demo_prompts.yaml --seeds 0 1 2
```

Use `argparse` or `typer`. Keep it simple.

Also support:

```bash
--json
--render
--save-dir
--max-steps
--headless
```

---

# Step 12: Add optional LLM parser adapter

Only after the deterministic version works.

In `parser.py`, add:

```python
def parse_prompt_with_llm(prompt: str, seed: int = 0) -> SceneRequest:
    ...
```

But keep it optional.

Behavior:

```text
If INFENV_USE_LLM=1 and API key exists:
    call LLM to emit SceneRequest JSON
Else:
    use deterministic parser
```

The LLM must output only the structured request, not engine code.

Add a prompt like:

```text
You translate user environment commands into a constrained JSON scene request.
Do not invent unsupported mechanics.
Valid families: rooms, maze, warehouse.
Valid colors: red, blue, green, yellow.
Valid goals: pickup, reach_goal, unlock_door, goto_object, place_object.
Return only JSON.
```

Important: the submission should still work without this.

---

# Step 13: Add tests

Minimum tests:

```text
test_parser.py
- parses two-room red locked door prompt
- parses maze blue key prompt
- defaults gracefully on vague prompt

test_validator.py
- valid two-room scene passes
- missing key for locked door fails
- object inside wall fails
- unreachable goal fails

test_agent.py
- agent solves pickup behind locked door
- agent solves reach goal behind locked door
- agent fails cleanly when no key exists

test_verifier.py
- pickup goal succeeds only after pickup
- unlock goal succeeds only after unlock
- reach goal succeeds only on goal tile
```

Run:

```bash
pytest
```

Acceptance criteria: all tests pass.

---

# Step 14: Write the README for reviewers

The README should be short and demo-first.

Structure:

```text
# InfEnv: Text-to-Playable 2D Environment Harness

## What it is
One paragraph.

## Why this design
Schema-first text-to-environment compiler.
Generated worlds are validated and solved with code-defined objectives.

## Install
pip install -e .

## Quick demos
3 commands.

## Supported prompt features
rooms, mazes, keys, locked doors, pickup objects, tables, goal zones.

## Architecture
text → SceneRequest → SceneSpec → validation → runtime → solver → verifier

## Evaluation
batch command and metrics.

## Limitations
2D only, symbolic solver, deterministic parser fallback, optional LLM parser.

## Path to 3D
Same scene IR can compile to Godot/MiniWorld later.
```

Add one architecture diagram as ASCII:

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

---

# Step 15: Polish the demo

Add a curated script:

```bash
python scripts/run_demo.py
```

This should run:

```text
1. Generate a two-room key-door-can world.
2. Save the scene JSON.
3. Save a screenshot.
4. Run the solver.
5. Save action trace.
6. Print verifier success.
```

Output:

```text
Demo complete.
Generated world: outputs/demo/spec.json
Screenshot: outputs/demo/preview.png
Trace: outputs/demo/trace.json
Verifier: SUCCESS
```

This is what a reviewer will actually care about.


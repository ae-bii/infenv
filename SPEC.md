# Agent Implementation Plan: Keyboard Play and TUI Startup Polish

## Goal

Add the next layer of reliability and usability to InfEnv.

Implement these three improvements:

```text
1. Make keyboard policy reliable by launching a pygame window for human play.
2. Verify batch environment generation independently from policy execution.
3. Improve TUI startup instructions so users immediately know what to do.
```

Do not rewrite the architecture. Keep the current LLM-first harness:

```text
prompt -> command parser -> LLM planner -> TaskSpec -> compiler -> MiniGrid runtime -> policy -> trace/artifacts
```

---

# Phase 1: Add dependencies

Update `pyproject.toml`.

Add:

```toml
"pygame",
```

Keep existing dependencies.

Reason:

```text
pygame is required for reliable human keyboard play with a real render window.
```

Acceptance:

```bash
UV_CACHE_DIR=.uv-cache uv sync --extra llm
UV_CACHE_DIR=.uv-cache uv run python -c "import pygame; print('pygame ok')"
```

---

# Phase 2: Verify batch environment generation

Current `batch` runs full policy episodes. Add a separate generation-only batch mode.

## 2.1 Add `generate_batch.py`

Add command alias:

```bash
python -m infenv generate-batch
```

Example:

```bash
UV_CACHE_DIR=.uv-cache uv run python -m infenv generate-batch \
  --prompts prompts/challenge_prompts.yaml \
  --seeds 0 1 2 \
  --llm-provider mock \
  --save-dir outputs/generated_batch \
  --no-progress
```

## 2.2 Add stricter generation validation

For each generated env:

```text
- task_spec.json exists
- resolved_env_spec.json exists
- preview.png exists
- env_id is known OR scene is non-null custom scene
- runtime reset succeeds
- runtime render succeeds
- custom scene dimensions are valid
- custom scene agent position is inside bounds
- custom scene objects are inside bounds
```

Add helper:

```python
def validate_generated_env_spec(resolved: ResolvedEnvSpec) -> list[ValidationCheck]:
    ...
```

## 2.3 Add tests

Create:

```text
tests/test_generate_batch.py
```

Tests:

```python
def test_generate_batch_writes_artifacts(tmp_path):
    ...

def test_generated_custom_scene_bounds_are_valid():
    ...
```

Acceptance:

```bash
UV_CACHE_DIR=.uv-cache uv run pytest tests/test_generate_batch.py
```

---

# Phase 3: Reliable keyboard play with pygame

The current keyboard policy prompts through stdin, and `policy_factory.py` disables keyboard. Replace that with a pygame-backed keyboard policy.

## 3.1 Implement pygame keyboard policy

Replace or supplement:

```text
src/infenv/policies/keyboard_policy.py
```

with:

```text
PygameKeyboardPolicy
```

Behavior:

```text
When policy=keyboard, create a pygame window.
Render env frames into the window.
Wait for keyboard events.
Map keys to MiniGrid primitive actions.
Return one action per key press.
Allow quitting safely.
```

Key mapping:

```text
W / Up Arrow      -> forward
A / Left Arrow    -> left
D / Right Arrow   -> right
Space             -> pickup
E / T             -> toggle
Q / Backspace     -> drop
Enter             -> done
Esc / window close -> done and mark cancelled/quit
```

Optional extras:

```text
R -> reset is not supported inside policy; show message instead.
H -> print help overlay.
```

## 3.2 Policy design

Implement:

```python
class PygameKeyboardPolicy:
    def __init__(
        self,
        env,
        *,
        window_title: str = "InfEnv Keyboard Play",
        fps: int = 30,
        scale: int = 3,
    ):
        ...

    def reset(self, task: dict[str, Any]) -> None:
        ...

    def act(self, obs: Any, info: dict[str, Any] | None = None) -> str:
        ...
```

Important:

```text
The policy should receive env in the constructor because it needs env.render().
```

Rendering logic:

```python
frame = self.env.render()
surface = pygame.surfarray.make_surface(frame.swapaxes(0, 1))
surface = pygame.transform.scale(surface, scaled_size)
screen.blit(surface, (0, 0))
pygame.display.flip()
```

Overlay text:

```text
Mission: ...
Controls: W/↑ forward | A/← left | D/→ right | Space pickup | E toggle | Q drop | Enter done | Esc quit
```

The overlay can be drawn with pygame font or printed once to stdout. A pygame overlay is better.

## 3.3 Update policy factory

Update `src/infenv/policy_factory.py`.

Replace:

```python
if policy == "keyboard":
    raise ValueError("keyboard policy is temporarily disabled")
```

with:

```python
if policy == "keyboard":
    return PygameKeyboardPolicy(env)
```

Also update policy literals everywhere:

```text
Literal["llm", "mock", "random", "keyboard", "vision_stub", "replay"]
```

This affects:

```text
src/infenv/cli.py
src/infenv/batch.py
src/infenv/command_parser.py
src/infenv/commands.py
src/infenv/policy_factory.py
README.md
AGENTS.md
tests
```

## 3.4 Add CLI examples

These should work:

Generate env:

```bash
UV_CACHE_DIR=.uv-cache uv run python -m infenv generate \
  --prompt "make a door key task and navigate to the goal" \
  --llm-provider mock \
  --save-dir outputs/playable_doorkey
```

Play generated env:

```bash
UV_CACHE_DIR=.uv-cache uv run python -m infenv run \
  --resolved-env-spec outputs/playable_doorkey/resolved_env_spec.json \
  --policy keyboard \
  --save-dir outputs/playable_doorkey_keyboard
```

Direct play:

```bash
UV_CACHE_DIR=.uv-cache uv run python -m infenv run \
  --env-id MiniGrid-FourRooms-v0 \
  --policy keyboard \
  --save-dir outputs/fourrooms_keyboard
```

Optional full agent path:

```bash
UV_CACHE_DIR=.uv-cache uv run python -m infenv agent \
  --prompt "make a door key task and navigate to the goal" \
  --llm-provider mock \
  --policy keyboard \
  --save-dir outputs/agent_keyboard
```

To support the final one, add `policy` to `AgentRunConfig` and `agent` CLI, or defer it if scope is too high. The minimum requirement is `run --policy keyboard`.

## 3.5 Headless-safe behavior

Tests should not open a real window.

Set:

```bash
SDL_VIDEODRIVER=dummy
```

Add tests that verify key mapping and policy factory, but avoid interactive blocking.

Create:

```text
tests/test_keyboard_policy.py
```

Tests:

```python
def test_keyboard_policy_key_mapping():
    ...

def test_policy_factory_returns_keyboard_policy(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    ...
```

Do not require actual human input in CI.

## 3.6 Manual acceptance

This one must be manually verified locally:

```bash
UV_CACHE_DIR=.uv-cache uv run python -m infenv run \
  --env-id MiniGrid-Empty-8x8-v0 \
  --policy keyboard \
  --save-dir outputs/keyboard_empty
```

Expected:

```text
A pygame window opens.
User can move with W/A/D or arrow keys.
Frames/trace/summary are written.
Esc/window close exits cleanly.
```

---

# Phase 4: Pixel-based policy and controller-style action adapter

The vision policy observes rendered frames, and outputs controller-style actions:

```text
move forward
move backward
move left
move right
mouse delta X
mouse delta Y
```

Add an interface for that now, even if no real vision model is included.

## 4.1 Add controller action model

Create:

```text
src/infenv/controller.py
```

Implement:

```python
from pydantic import BaseModel, ConfigDict


class ControllerAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    move_forward: float = 0.0
    move_backward: float = 0.0
    move_left: float = 0.0
    move_right: float = 0.0
    mouse_delta_x: float = 0.0
    mouse_delta_y: float = 0.0

    # Optional extensions for MiniGrid-like interaction.
    interact: bool = False
    pickup: bool = False
    drop: bool = False
    done: bool = False


class ControllerActionTrace(BaseModel):
    controller_action: ControllerAction
    translated_action: str
    reason: str
```

Reason for optional extensions:

```text
The quoted controller interface only covers movement/camera, but MiniGrid tasks often require pickup/toggle/drop/done. Keep the core fields compatible with the quoted policy, but allow optional buttons for MiniGrid completion.
```

## 4.2 Add adapter to MiniGrid actions

Create:

```text
src/infenv/controller_adapter.py
```

Implement a stateful adapter:

```python
class MiniGridControllerAdapter:
    def __init__(self, *, turn_threshold: float = 0.25, move_threshold: float = 0.25):
        self.queue: deque[str] = deque()

    def translate(self, action: ControllerAction) -> str:
        ...
```

Translation rules:

```text
done       -> done
pickup     -> pickup
drop       -> drop
interact   -> toggle

mouse_delta_x > threshold  -> right
mouse_delta_x < -threshold -> left

move_forward > threshold -> forward

move_backward > threshold:
  MiniGrid has no backward primitive.
  Queue ["right", "right", "forward"] and return the first action.

move_left > threshold:
  MiniGrid has no strafe primitive.
  Queue ["left", "forward"] and return the first action.

move_right > threshold:
  MiniGrid has no strafe primitive.
  Queue ["right", "forward"] and return the first action.

No meaningful controller input -> done or left?
Prefer "done" only if policy explicitly says done.
Otherwise return "left" as safe exploration fallback.
```

Better fallback:

```text
If all controller values are near zero and no buttons are set, return "left" with reason "idle controller fallback".
```

## 4.3 Add pixel policy protocol

Create:

```text
src/infenv/policies/pixel_policy.py
```

Implement:

```python
from typing import Protocol, Any
import numpy as np
from infenv.controller import ControllerAction


class PixelPolicy(Protocol):
    def reset(self, task: dict[str, Any]) -> None:
        ...

    def act_pixels(self, frame: np.ndarray, info: dict[str, Any]) -> ControllerAction:
        ...


class PixelStubPolicy:
    def __init__(self):
        self.step = 0
        self.last_reason = None
        self.adapter = MiniGridControllerAdapter()

    def reset(self, task):
        self.step = 0

    def act(self, obs, info=None):
        frame = info.get("rendered_frame") or ...
        controller_action = self.act_pixels(frame, info or {})
        primitive = self.adapter.translate(controller_action)
        self.last_reason = f"pixel stub controller={controller_action.model_dump()} -> {primitive}"
        return primitive

    def act_pixels(self, frame, info):
        ...
```

Important: the policy should use `env.render()` frames, not symbolic grid info. Since the current `PolicyRunner` passes only `obs` and `info`, add one of these:

Option A, preferred:

```text
Add optional method env.render_for_policy() or pass rendered_frame into info before policy.act.
```

In `PolicyRunner.run`, before `policy.act`:

```python
if getattr(policy, "requires_pixels", False):
    frame = self.env.render()
    info = {**info, "rendered_frame": frame}
```

Option B:

```text
Give PixelStubPolicy access to env in constructor.
```

Preferred is Option A because it keeps policies decoupled.

## 4.4 Update policy factory

Add policy names:

```text
pixel_stub
controller_stub
```

Or rename existing `vision_stub` to support this path.

Recommended:

```text
Keep vision_stub as alias.
Implement PixelStubPolicy underneath.
```

In factory:

```python
if policy in {"vision_stub", "pixel_stub"}:
    return PixelStubPolicy()
```

## 4.5 Trace controller actions

Update `PolicyRunner` trace records.

If policy exposes:

```python
last_controller_action
last_translated_action
```

include:

```json
"controller_action": {...},
"translated_action": "forward"
```

This matters for demonstrating compatibility with their mounted vision policy.

## 4.6 Tests

Create:

```text
tests/test_controller_adapter.py
tests/test_pixel_policy.py
```

Tests:

```python
def test_controller_forward_maps_to_forward():
    ...

def test_mouse_delta_maps_to_turn():
    ...

def test_backward_queues_turn_turn_forward():
    ...

def test_pixel_stub_policy_returns_valid_minigrid_action():
    ...
```

Acceptance:

```bash
UV_CACHE_DIR=.uv-cache uv run pytest tests/test_controller_adapter.py tests/test_pixel_policy.py
```

---

# Phase 5: TUI startup directions

Current TUI startup should be more explicit. Improve the onboarding copy.

## 5.1 Update initial startup log

In `src/infenv/tui.py`, update `on_mount`.

Desired startup text:

```text
InfEnv ready.

Workflow:
1. Generate an environment:
   /generate a door key task with a locked red door, a red key, and a goal behind the door

2. Run a policy:
   /run llm
   /run mock
   /run random
   /run keyboard

3. List options:
   /list templates
   /list envs

4. Configure LLM:
   /config provider=mock
   /config provider=openai api_key=...

Artifacts will be written under:
outputs/tui_<timestamp>/

Keyboard play:
- Use /run keyboard after generating an environment.
- Controls: W/↑ forward, A/← turn left, D/→ turn right, Space pickup, E toggle, Q drop, Enter done, Esc quit.
```

Make it concise enough to fit the TUI but much clearer than only “Type /help”.

## 5.2 Update help lines

Update `command_help_lines()` in `command_parser.py`.

Include:

```text
/generate <prompt>
/run llm
/run mock
/run random
/run keyboard
/run vision
/list templates
/list envs
/config provider=mock
/config provider=openai api_key=...
/save-config
/stop
/help
/exit
```

If keyboard is implemented, remove “keyboard disabled” messaging.

If keyboard remains unavailable in TUI, do not list it. But after Phase 4, it should be available.

## 5.3 Add TUI startup tests

Create or update:

```text
tests/test_tui_startup.py
```

Test pure functions if possible.

```python
def test_tui_startup_text_mentions_generate_run_and_keyboard():
    text = startup_help_text()
    assert "/generate" in text
    assert "/run keyboard" in text
    assert "/list templates" in text
    assert "outputs/tui_" in text
```

If `on_mount` is hard to test, extract startup text into:

```python
def startup_help_text(session_dir: Path) -> str:
    ...
```

Then test that.

---

# Phase 6: Docs updates

Update `README.md`.

Add sections:

```text
Keyboard play
Pixel/controller policy interface
Batch generation
TUI workflow
```

Add commands:

```bash
UV_CACHE_DIR=.uv-cache uv run python -m infenv run \
  --env-id MiniGrid-FourRooms-v0 \
  --policy keyboard \
  --save-dir outputs/fourrooms_keyboard
```

```bash
UV_CACHE_DIR=.uv-cache uv run python -m infenv generate-batch \
  --prompts prompts/challenge_prompts.yaml \
  --seeds 0 1 2 \
  --llm-provider mock \
  --save-dir outputs/generated_batch \
  --no-progress
```

Do **not** tell Codex to run keyboard policy because that opens a pygame window and is not ideal for headless automation. Say keyboard play is manually testable locally.

---

# Phase 8: Tests and acceptance suite

Add tests:

```text
tests/test_generate_batch.py
tests/test_keyboard_policy.py
tests/test_controller_adapter.py
tests/test_pixel_policy.py
tests/test_tui_startup.py
```

Update existing tests for policy literals and docs.

## Required automated acceptance

```bash
UV_CACHE_DIR=.uv-cache uv run pytest
```

```bash
UV_CACHE_DIR=.uv-cache uv run python -m infenv generate-batch \
  --prompts prompts/challenge_prompts.yaml \
  --seeds 0 1 2 \
  --llm-provider mock \
  --save-dir outputs/generated_batch \
  --no-progress
```

```bash
UV_CACHE_DIR=.uv-cache uv run python -m infenv batch \
  --prompts prompts/challenge_prompts.yaml \
  --seeds 0 \
  --policy llm \
  --llm-provider mock \
  --save-dir outputs/batch_mock \
  --no-progress
```

```bash
UV_CACHE_DIR=.uv-cache uv run python scripts/reviewer_demo.py \
  --llm-provider mock \
  --no-progress
```

## Required manual acceptance

Run locally, not in CI:

```bash
UV_CACHE_DIR=.uv-cache uv run python -m infenv run \
  --env-id MiniGrid-Empty-8x8-v0 \
  --policy keyboard \
  --save-dir outputs/keyboard_empty
```

Expected:

```text
pygame window opens
W/A/D or arrows control the agent
Space picks up
E toggles doors
Q drops
Enter finishes
Esc/window close exits cleanly
trace.json and summary.md are written
```

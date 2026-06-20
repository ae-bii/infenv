# Agent Implementation Plan: Rewrite InfEnv as an LLM-First MiniGrid Agent Harness

## Mission

Improve the agent harness.

Build an **agent harness** that:

```text
accepts text commands
constructs playable environments in a game/physics engine
maneuvers through the generated environments
runs inside Codex / Claude Code / another execution context
```

Therefore, the new repo should be:

```text
LLM text command
  -> LLM environment planner
  -> TaskSpec
  -> MiniGrid environment
  -> LLM navigator policy
  -> action loop
  -> trace / frames / replay / summary artifacts
```

MiniGrid is the 2D game engine.

InfEnv is the LLM-first agent harness.

This is a clean rewrite. Do **not** preserve backwards compatibility with the old custom engine. Delete or replace old native `SceneSpec`, `World`, `renderer`, `validator`, `solver`, template registry, and native-engine tests as needed.

Use:

```text
cyclopts = CLI framework
tqdm = progress bars
MiniGrid = game engine
OpenAI-compatible LLM = real planner/navigator
mock LLM = offline tests and Codex smoke runs
```

---

# Phase 1: Target repo layout

Final layout should look like this:

```text
src/infenv/
  __init__.py
  __main__.py
  cli.py

  specs.py
  llm.py
  planner.py
  catalog.py
  compiler.py
  runtime.py
  observation_text.py
  actions.py
  progress.py
  runner.py
  agent_loop.py
  artifacts.py
  batch.py
  validate_agent.py

  policies/
    __init__.py
    base.py
    llm_navigator.py
    mock_navigator.py
    random_policy.py
    replay_policy.py
    keyboard_policy.py
    vision_stub.py

tests/
  test_specs.py
  test_llm_mock.py
  test_planner_mock.py
  test_catalog.py
  test_compiler.py
  test_runtime.py
  test_observation_text.py
  test_actions.py
  test_progress.py
  test_llm_navigator.py
  test_runner.py
  test_agent_loop.py
  test_artifacts.py
  test_cli.py
  test_batch.py
  test_reviewer_demo.py

scripts/
  reviewer_demo.py
  codex_demo.sh

prompts/
  challenge_prompts.yaml

AGENTS.md
.env.example
README.md
```

Delete old tests that depend on the native engine.

---

# Phase 2: Dependencies

Update `pyproject.toml`.

```toml
[project]
dependencies = [
    "cyclopts",
    "gymnasium",
    "minigrid",
    "numpy",
    "pydantic",
    "pyyaml",
    "rich",
    "pillow",
    "tqdm",
]

[project.optional-dependencies]
llm = ["openai"]

[dependency-groups]
dev = [
    "pytest",
]
```

Acceptance:

```bash
uv sync --extra llm
uv run python -c "import cyclopts, tqdm, gymnasium, minigrid; print('ok')"
```

---

# Phase 3: Core specs

Create `src/infenv/specs.py`.

```python
from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class GoalSpec(BaseModel):
    kind: Literal[
        "reach_goal",
        "pickup",
        "open",
        "unlock",
        "goto_object",
        "goto_door",
        "put_near",
        "avoid",
        "sequence",
        "freeform",
    ]
    target: str | None = None
    color: str | None = None
    object_type: str | None = None
    source: str | None = None
    destination: str | None = None
    steps: list["GoalSpec"] = Field(default_factory=list)
    text: str | None = None


GoalSpec.model_rebuild()


class TaskSpec(BaseModel):
    """
    LLM-produced semantic task plan.
    This is not a raw grid layout. It describes the environment/task to construct.
    """

    prompt: str
    mission: str

    backend: Literal["minigrid"] = "minigrid"

    template: str
    env_id: str | None = None

    seed: int = 0
    difficulty: int = 1

    size: int | None = None
    width: int | None = None
    height: int | None = None

    num_rooms: int | None = None
    num_objects: int | None = None
    num_distractors: int = 0
    num_obstacles: int = 0

    colors: list[str] = Field(default_factory=list)
    object_types: list[str] = Field(default_factory=list)

    goal: GoalSpec | None = None

    requires_navigation: bool = True
    use_custom_layout: bool = False
    custom_layout_hint: str | None = None


class ResolvedEnvSpec(BaseModel):
    """
    Concrete runnable environment spec.
    This is what the runtime uses to instantiate MiniGrid.
    """

    backend: Literal["minigrid"] = "minigrid"

    env_id: str | None = None
    kwargs: dict[str, Any] = Field(default_factory=dict)

    template: str
    mission: str
    seed: int
    render_mode: str = "rgb_array"

    task: TaskSpec


class AgentRunConfig(BaseModel):
    prompt: str
    seed: int = 0

    planner_model: str = "gpt-5.5"
    navigator_model: str = "gpt-5.5"

    llm_provider: Literal["openai", "mock"] = "openai"

    max_steps: int = 200
    obs_mode: Literal["text", "symbolic", "rgb", "multimodal"] = "text"
    save_frames: bool = True
    show_progress: bool = True
```

Acceptance:

```bash
uv run python -c "from infenv.specs import TaskSpec, ResolvedEnvSpec, AgentRunConfig; print('ok')"
```

---

# Phase 4: LLM client abstraction

Create `src/infenv/llm.py`.

Requirements:

1. One protocol for LLM calls.
2. Real OpenAI implementation.
3. Mock implementation for tests and offline Codex runs.
4. Do **not** silently fall back from OpenAI to mock.
5. If `OPENAI_API_KEY` is missing and provider is `openai`, fail clearly.

```python
from __future__ import annotations

import json
import os
from typing import Any, Protocol


class LLMClient(Protocol):
    def complete_json(
        self,
        *,
        system: str,
        prompt: str,
        schema: dict[str, Any],
    ) -> dict[str, Any]:
        ...

    def complete_text(self, *, system: str, prompt: str) -> str:
        ...


class OpenAIClient:
    def __init__(self, model: str):
        self.model = model

    def _client(self):
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "LLM provider is set to openai but OPENAI_API_KEY is missing. "
                "Set OPENAI_API_KEY or run with --llm-provider mock for offline smoke tests."
            )

        try:
            from openai import OpenAI
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "openai package is missing. Run: uv sync --extra llm"
            ) from exc

        base_url = os.environ.get("OPENAI_BASE_URL") or None
        return OpenAI(api_key=api_key, base_url=base_url)

    def complete_json(
        self,
        *,
        system: str,
        prompt: str,
        schema: dict[str, Any],
    ) -> dict[str, Any]:
        client = self._client()
        response = client.responses.create(
            model=self.model,
            instructions=system,
            input=prompt,
            text={
                "format": {
                    "type": "json_schema",
                    "name": "response",
                    "strict": True,
                    "schema": schema,
                }
            },
        )
        return json.loads(response.output_text)

    def complete_text(self, *, system: str, prompt: str) -> str:
        client = self._client()
        response = client.responses.create(
            model=self.model,
            instructions=system,
            input=prompt,
        )
        return response.output_text


class MockLLMClient:
    """
    Deterministic mock used for tests and offline smoke runs.
    This is intentionally not pretending to be real LLM behavior.
    """

    def complete_json(
        self,
        *,
        system: str,
        prompt: str,
        schema: dict[str, Any],
    ) -> dict[str, Any]:
        lower = prompt.lower()
        schema_text = str(schema).lower()

        if "action" in schema_text and "reason" in schema_text:
            return {
                "action": "forward",
                "reason": "mock navigator advances forward",
            }

        template = "empty"

        if "door key" in lower or "locked door" in lower:
            template = "door_key"
        elif "unlock" in lower and "pick" in lower:
            template = "unlock_pickup"
        elif "unlock" in lower:
            template = "unlock"
        elif "lava gap" in lower:
            template = "lava_gap"
        elif "lava" in lower and "cross" in lower:
            template = "crossing"
        elif "dynamic" in lower or "moving obstacle" in lower:
            template = "dynamic_obstacles"
        elif "four rooms" in lower or "four room" in lower:
            template = "four_rooms"
        elif "multi room" in lower or "many rooms" in lower:
            template = "multi_room"
        elif "fetch" in lower or "pick up" in lower:
            template = "fetch"
        elif "put" in lower and "near" in lower:
            template = "put_near"
        elif "go to door" in lower or "goto door" in lower:
            template = "goto_door"
        elif "go to object" in lower or "goto object" in lower:
            template = "goto_object"
        elif "memory" in lower:
            template = "memory"
        elif "playground" in lower:
            template = "playground"

        return {
            "prompt": prompt,
            "mission": prompt,
            "backend": "minigrid",
            "template": template,
            "env_id": None,
            "seed": 0,
            "difficulty": 1,
            "size": None,
            "width": None,
            "height": None,
            "num_rooms": None,
            "num_objects": None,
            "num_distractors": 0,
            "num_obstacles": 0,
            "colors": [],
            "object_types": [],
            "goal": {"kind": "freeform", "text": prompt},
            "requires_navigation": True,
            "use_custom_layout": False,
            "custom_layout_hint": None,
        }

    def complete_text(self, *, system: str, prompt: str) -> str:
        return "mock response"


def make_llm_client(provider: str, model: str) -> LLMClient:
    if provider == "mock":
        return MockLLMClient()
    if provider == "openai":
        return OpenAIClient(model=model)
    raise ValueError(f"unknown llm provider: {provider}")
```

Acceptance:

```bash
uv run python -c "from infenv.llm import make_llm_client; print(make_llm_client('mock', 'x'))"
```

---

# Phase 5: LLM environment planner

Create `src/infenv/planner.py`.

The LLM planner is the default parser.

```python
from __future__ import annotations

from infenv.llm import LLMClient
from infenv.specs import TaskSpec


PLANNER_SYSTEM_PROMPT = """
You are an environment-construction agent.

Your job is to convert a user text command into TaskSpec JSON for a MiniGrid-backed environment harness.

The environment must be playable in 2D.

Choose one template:
empty, door_key, unlock, unlock_pickup, blocked_unlock_pickup, key_corridor,
locked_room, four_rooms, multi_room, goto_object, goto_door, fetch, put_near,
red_blue_door, lava_gap, crossing, dynamic_obstacles, memory, playground.

You may set env_id directly if the user clearly requests a specific MiniGrid environment.

Prefer stock MiniGrid environments when possible.
Set use_custom_layout=false unless no stock MiniGrid template can reasonably express the command.

Set requires_navigation=true unless the user only asks to generate the scene.

Return only JSON matching TaskSpec.
Do not include markdown.
Do not invent unsupported backend names.
""".strip()


class LLMEnvironmentPlanner:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def plan(self, prompt: str, *, seed: int = 0) -> TaskSpec:
        payload = self.llm.complete_json(
            system=PLANNER_SYSTEM_PROMPT,
            prompt=f"seed={seed}\ncommand={prompt}",
            schema=TaskSpec.model_json_schema(),
        )
        task = TaskSpec.model_validate(payload)
        return task.model_copy(update={"prompt": prompt, "seed": seed})


class MockEnvironmentPlanner:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def plan(self, prompt: str, *, seed: int = 0) -> TaskSpec:
        payload = self.llm.complete_json(
            system=PLANNER_SYSTEM_PROMPT,
            prompt=prompt,
            schema=TaskSpec.model_json_schema(),
        )
        task = TaskSpec.model_validate(payload)
        return task.model_copy(update={"prompt": prompt, "mission": prompt, "seed": seed})


def make_planner(provider: str, llm: LLMClient):
    if provider == "mock":
        return MockEnvironmentPlanner(llm)
    return LLMEnvironmentPlanner(llm)
```

Acceptance:

```bash
uv run python -m infenv parse \
  --prompt "make a lava crossing task and navigate to the goal" \
  --llm-provider mock \
  --json
```

---

# Phase 6: MiniGrid catalog

Create `src/infenv/catalog.py`.

```python
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TemplateInfo:
    name: str
    description: str
    env_ids: tuple[str, ...]


TEMPLATE_CATALOG: dict[str, TemplateInfo] = {
    "empty": TemplateInfo(
        "empty",
        "Empty room with a goal.",
        (
            "MiniGrid-Empty-5x5-v0",
            "MiniGrid-Empty-6x6-v0",
            "MiniGrid-Empty-8x8-v0",
            "MiniGrid-Empty-16x16-v0",
        ),
    ),
    "door_key": TemplateInfo(
        "door_key",
        "Locked door, matching key, goal behind door.",
        (
            "MiniGrid-DoorKey-5x5-v0",
            "MiniGrid-DoorKey-6x6-v0",
            "MiniGrid-DoorKey-8x8-v0",
            "MiniGrid-DoorKey-16x16-v0",
        ),
    ),
    "unlock": TemplateInfo(
        "unlock",
        "Unlock a door.",
        ("MiniGrid-Unlock-v0",),
    ),
    "unlock_pickup": TemplateInfo(
        "unlock_pickup",
        "Unlock a door and pick up target object.",
        ("MiniGrid-UnlockPickup-v0",),
    ),
    "blocked_unlock_pickup": TemplateInfo(
        "blocked_unlock_pickup",
        "Unblock, unlock, and pick up target.",
        ("MiniGrid-BlockedUnlockPickup-v0",),
    ),
    "key_corridor": TemplateInfo(
        "key_corridor",
        "Find key in corridor layout.",
        (
            "MiniGrid-KeyCorridorS3R1-v0",
            "MiniGrid-KeyCorridorS3R2-v0",
            "MiniGrid-KeyCorridorS3R3-v0",
            "MiniGrid-KeyCorridorS4R3-v0",
            "MiniGrid-KeyCorridorS5R3-v0",
        ),
    ),
    "locked_room": TemplateInfo(
        "locked_room",
        "Locked room task.",
        (
            "MiniGrid-LockedRoom-v0",
        ),
    ),
    "four_rooms": TemplateInfo(
        "four_rooms",
        "Four connected rooms.",
        ("MiniGrid-FourRooms-v0",),
    ),
    "multi_room": TemplateInfo(
        "multi_room",
        "Chain of connected rooms.",
        (
            "MiniGrid-MultiRoom-N2-S4-v0",
            "MiniGrid-MultiRoom-N4-S5-v0",
            "MiniGrid-MultiRoom-N6-v0",
        ),
    ),
    "goto_object": TemplateInfo(
        "goto_object",
        "Go to a specified object.",
        (
            "MiniGrid-GoToObject-6x6-N2-v0",
            "MiniGrid-GoToObject-8x8-N2-v0",
        ),
    ),
    "goto_door": TemplateInfo(
        "goto_door",
        "Go to a specified door.",
        ("MiniGrid-GoToDoor-8x8-v0",),
    ),
    "fetch": TemplateInfo(
        "fetch",
        "Pick up target object among distractors.",
        (
            "MiniGrid-Fetch-5x5-N2-v0",
            "MiniGrid-Fetch-6x6-N2-v0",
            "MiniGrid-Fetch-8x8-N3-v0",
        ),
    ),
    "put_near": TemplateInfo(
        "put_near",
        "Put one object near another.",
        (
            "MiniGrid-PutNear-6x6-N2-v0",
            "MiniGrid-PutNear-8x8-N3-v0",
        ),
    ),
    "red_blue_door": TemplateInfo(
        "red_blue_door",
        "Open red and blue doors in order.",
        (
            "MiniGrid-RedBlueDoors-6x6-v0",
            "MiniGrid-RedBlueDoors-8x8-v0",
        ),
    ),
    "lava_gap": TemplateInfo(
        "lava_gap",
        "Cross through a safe lava gap.",
        (
            "MiniGrid-LavaGapS5-v0",
            "MiniGrid-LavaGapS6-v0",
            "MiniGrid-LavaGapS7-v0",
        ),
    ),
    "crossing": TemplateInfo(
        "crossing",
        "Cross lava or wall barriers.",
        (
            "MiniGrid-LavaCrossingS9N1-v0",
            "MiniGrid-LavaCrossingS9N2-v0",
            "MiniGrid-LavaCrossingS11N5-v0",
            "MiniGrid-SimpleCrossingS9N1-v0",
            "MiniGrid-SimpleCrossingS11N5-v0",
        ),
    ),
    "dynamic_obstacles": TemplateInfo(
        "dynamic_obstacles",
        "Avoid moving obstacles.",
        (
            "MiniGrid-Dynamic-Obstacles-5x5-v0",
            "MiniGrid-Dynamic-Obstacles-6x6-v0",
            "MiniGrid-Dynamic-Obstacles-8x8-v0",
            "MiniGrid-Dynamic-Obstacles-16x16-v0",
        ),
    ),
    "memory": TemplateInfo(
        "memory",
        "Remember cue and choose matching target.",
        (
            "MiniGrid-MemoryS7-v0",
            "MiniGrid-MemoryS11-v0",
            "MiniGrid-MemoryS13-v0",
        ),
    ),
    "playground": TemplateInfo(
        "playground",
        "Open-ended object interaction playground.",
        ("MiniGrid-Playground-v0",),
    ),
}


def list_templates() -> list[str]:
    return sorted(TEMPLATE_CATALOG)


def list_env_ids() -> list[str]:
    env_ids: list[str] = []
    for info in TEMPLATE_CATALOG.values():
        env_ids.extend(info.env_ids)
    return sorted(set(env_ids))


def get_template(name: str) -> TemplateInfo:
    normalized = name.strip().lower()
    if normalized not in TEMPLATE_CATALOG:
        raise ValueError(f"unknown template: {name}")
    return TEMPLATE_CATALOG[normalized]
```

Acceptance:

```bash
uv run python -m infenv list-templates
uv run python -m infenv list-envs
```

---

# Phase 7: Compiler

Create `src/infenv/compiler.py`.

```python
from __future__ import annotations

from infenv.catalog import get_template
from infenv.specs import ResolvedEnvSpec, TaskSpec


def compile_task(task: TaskSpec) -> ResolvedEnvSpec:
    if task.backend != "minigrid":
        raise ValueError(f"unsupported backend: {task.backend}")

    if task.env_id:
        env_id = task.env_id
    else:
        info = get_template(task.template)
        env_id = choose_env_id(info.env_ids, difficulty=task.difficulty, size=task.size)

    return ResolvedEnvSpec(
        backend="minigrid",
        env_id=env_id,
        kwargs={},
        template=task.template,
        mission=task.mission,
        seed=task.seed,
        render_mode="rgb_array",
        task=task,
    )


def choose_env_id(
    env_ids: tuple[str, ...],
    *,
    difficulty: int,
    size: int | None = None,
) -> str:
    if not env_ids:
        raise ValueError("no env IDs available")

    if size is not None:
        size_tokens = (f"{size}x{size}", f"S{size}")
        for env_id in env_ids:
            if any(token in env_id for token in size_tokens):
                return env_id

    index = min(max(difficulty, 1) - 1, len(env_ids) - 1)
    return env_ids[index]
```

Acceptance:

```bash
uv run python -m infenv compile \
  --prompt "make a difficult lava crossing task" \
  --llm-provider mock \
  --json
```

---

# Phase 8: Actions

Create `src/infenv/actions.py`.

```python
from __future__ import annotations

MINIGRID_ACTIONS = {
    "left": 0,
    "right": 1,
    "forward": 2,
    "pickup": 3,
    "drop": 4,
    "toggle": 5,
    "done": 6,
}

VALID_ACTION_NAMES = tuple(MINIGRID_ACTIONS)


def normalize_action(action: int | str) -> int:
    if isinstance(action, int):
        if 0 <= action <= 6:
            return action
        raise ValueError(f"invalid MiniGrid action index: {action}")

    name = action.strip().lower()
    if name not in MINIGRID_ACTIONS:
        raise ValueError(
            f"invalid action {action!r}. "
            f"Valid actions: {', '.join(VALID_ACTION_NAMES)}"
        )
    return MINIGRID_ACTIONS[name]


def action_name(action: int | str) -> str:
    if isinstance(action, str):
        return action.strip().lower()
    for name, index in MINIGRID_ACTIONS.items():
        if index == action:
            return name
    return str(action)
```

Acceptance:

```bash
uv run pytest tests/test_actions.py
```

---

# Phase 9: Progress utilities with tqdm

Create `src/infenv/progress.py`.

```python
from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from typing import TypeVar

from tqdm.auto import tqdm

T = TypeVar("T")


def progress_enabled(disable: bool | None = None) -> bool:
    if disable is not None:
        return not disable
    if os.environ.get("INFENV_NO_PROGRESS") == "1":
        return False
    if os.environ.get("CI") == "true":
        return False
    return True


def track(
    iterable: Iterable[T],
    *,
    total: int | None = None,
    desc: str | None = None,
    disable: bool | None = None,
) -> Iterator[T]:
    if progress_enabled(disable):
        yield from tqdm(iterable, total=total, desc=desc)
    else:
        yield from iterable
```

Rules:

```text
Use tqdm in:
- agent navigation loop
- batch evaluation
- reviewer demo
- replay
- validate-agent

Do not show progress bars when:
- --no-progress is passed
- INFENV_NO_PROGRESS=1
- CI=true
- command prints JSON to stdout
```

Acceptance:

```bash
uv run pytest tests/test_progress.py
```

---

# Phase 10: MiniGrid runtime

Create `src/infenv/runtime.py`.

```python
from __future__ import annotations

from typing import Any

import gymnasium as gym
import minigrid  # noqa: F401
from minigrid.wrappers import FullyObsWrapper, RGBImgObsWrapper, SymbolicObsWrapper

from infenv.actions import normalize_action
from infenv.specs import ResolvedEnvSpec


class MiniGridRuntime:
    def __init__(
        self,
        spec: ResolvedEnvSpec,
        *,
        obs_mode: str = "text",
        render_mode: str = "rgb_array",
    ):
        self.spec = spec
        self.obs_mode = obs_mode
        self.render_mode = render_mode
        self.env = self._make_env()

    def _make_env(self):
        if self.spec.env_id is None:
            raise ValueError("MiniGrid runtime requires env_id")

        env = gym.make(
            self.spec.env_id,
            render_mode=self.render_mode,
            **self.spec.kwargs,
        )

        if self.obs_mode == "rgb":
            env = RGBImgObsWrapper(env)
        elif self.obs_mode == "symbolic":
            env = SymbolicObsWrapper(env)
        elif self.obs_mode == "full":
            env = FullyObsWrapper(env)

        return env

    @property
    def action_space(self):
        return self.env.action_space

    @property
    def observation_space(self):
        return self.env.observation_space

    def reset(self, seed: int | None = None) -> tuple[Any, dict[str, Any]]:
        obs, info = self.env.reset(seed=self.spec.seed if seed is None else seed)
        return obs, self._augment_info(info)

    def step(self, action: int | str):
        normalized = normalize_action(action)
        obs, reward, terminated, truncated, info = self.env.step(normalized)
        return obs, float(reward), bool(terminated), bool(truncated), self._augment_info(info)

    def render(self):
        return self.env.render()

    def close(self) -> None:
        self.env.close()

    def _augment_info(self, info: dict[str, Any]) -> dict[str, Any]:
        return {
            **info,
            "backend": "minigrid",
            "env_id": self.spec.env_id,
            "template": self.spec.template,
            "mission": self.spec.mission,
            "task": self.spec.task.model_dump(mode="json"),
        }
```

Acceptance:

```bash
uv run python -m infenv run \
  --env-id MiniGrid-Empty-8x8-v0 \
  --policy random \
  --max-steps 10 \
  --save-dir outputs/runtime_smoke
```

---

# Phase 11: Observation text

Create `src/infenv/observation_text.py`.

The LLM navigator should not receive raw arrays. It needs compact text.

```python
from __future__ import annotations

from typing import Any

from infenv.actions import VALID_ACTION_NAMES


def make_text_observation(
    obs: Any,
    info: dict[str, Any],
    *,
    last_action: str | None = None,
    last_reward: float | None = None,
    step: int | None = None,
) -> str:
    mission = info.get("mission", "")
    env_id = info.get("env_id", "")
    template = info.get("template", "")

    parts = [
        f"Mission: {mission}",
        f"Environment: {env_id}",
        f"Template: {template}",
    ]

    if step is not None:
        parts.append(f"Step: {step}")
    if last_action is not None:
        parts.append(f"Last action: {last_action}")
    if last_reward is not None:
        parts.append(f"Last reward: {last_reward}")

    parts.append("")
    parts.append("Observation summary:")

    if isinstance(obs, dict):
        if "mission" in obs:
            parts.append(f"- Env mission: {obs['mission']}")
        if "direction" in obs:
            parts.append(f"- Direction index: {obs['direction']}")
        if "image" in obs:
            image = obs["image"]
            shape = getattr(image, "shape", None)
            parts.append(f"- Image observation shape: {shape}")
    else:
        shape = getattr(obs, "shape", None)
        parts.append(f"- Raw observation type: {type(obs).__name__}")
        if shape is not None:
            parts.append(f"- Raw observation shape: {shape}")

    parts.append("")
    parts.append("Valid actions:")
    parts.append(", ".join(VALID_ACTION_NAMES))

    return "\n".join(parts)
```

Acceptance:

```bash
uv run pytest tests/test_observation_text.py
```

---

# Phase 12: Policies

Create `src/infenv/policies/base.py`.

```python
from __future__ import annotations

from typing import Any, Protocol


class Policy(Protocol):
    def reset(self, task: dict[str, Any]) -> None:
        ...

    def act(self, obs: Any, info: dict[str, Any] | None = None) -> int | str:
        ...
```

Create `src/infenv/policies/random_policy.py`.

```python
from __future__ import annotations

from typing import Any


class RandomPolicy:
    def __init__(self, action_space):
        self.action_space = action_space
        self.last_reason = "random policy"

    def reset(self, task: dict[str, Any]) -> None:
        self.last_reason = "random policy reset"

    def act(self, obs: Any, info: dict[str, Any] | None = None) -> int:
        self.last_reason = "sampled from action space"
        return int(self.action_space.sample())
```

Create `src/infenv/policies/llm_navigator.py`.

```python
from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from infenv.actions import VALID_ACTION_NAMES
from infenv.llm import LLMClient
from infenv.observation_text import make_text_observation


NAVIGATOR_SYSTEM_PROMPT = """
You control an agent in a 2D MiniGrid environment.

Your goal is to complete the mission.

At each step, choose exactly one action:
left, right, forward, pickup, drop, toggle, done.

Rules:
- Use left/right to rotate.
- Use forward to move.
- Use pickup when the agent can pick up a useful object.
- Use toggle to open or unlock doors.
- Use drop when the mission requires placing an object.
- Use done only when the mission appears complete.
- Avoid lava and moving obstacles.
- If blocked, turn or choose a different route.

Return only JSON:
{"action": "...", "reason": "..."}
""".strip()


class NavigatorResponse(BaseModel):
    action: str
    reason: str


class LLMNavigatorPolicy:
    def __init__(self, llm: LLMClient, *, max_history: int = 20):
        self.llm = llm
        self.max_history = max_history
        self.history: list[dict[str, str]] = []
        self.last_reason: str | None = None

    def reset(self, task: dict[str, Any]) -> None:
        self.history = []
        self.last_reason = None

    def act(self, obs: Any, info: dict[str, Any] | None = None) -> str:
        info = info or {}
        text_obs = make_text_observation(obs, info)
        history_text = "\n".join(
            f"- action={item['action']}; reason={item['reason']}"
            for item in self.history[-self.max_history :]
        )

        prompt = f"""
{text_obs}

Recent action history:
{history_text or "none"}

Choose the next action.
""".strip()

        payload = self.llm.complete_json(
            system=NAVIGATOR_SYSTEM_PROMPT,
            prompt=prompt,
            schema=NavigatorResponse.model_json_schema(),
        )
        response = NavigatorResponse.model_validate(payload)
        action = response.action.strip().lower()

        if action not in VALID_ACTION_NAMES:
            action = "done"
            self.last_reason = "invalid action from LLM; defaulted to done"
        else:
            self.last_reason = response.reason

        self.history.append({"action": action, "reason": self.last_reason})
        return action
```

Create `src/infenv/policies/mock_navigator.py`.

```python
from __future__ import annotations

from typing import Any


class MockNavigatorPolicy:
    def __init__(self):
        self.step = 0
        self.last_reason = None
        self.actions = ["forward", "right", "forward", "pickup", "toggle", "forward", "done"]

    def reset(self, task: dict[str, Any]) -> None:
        self.step = 0
        self.last_reason = "mock reset"

    def act(self, obs: Any, info: dict[str, Any] | None = None) -> str:
        action = self.actions[self.step % len(self.actions)]
        self.step += 1
        self.last_reason = f"mock selected {action}"
        return action
```

Create `src/infenv/policies/replay_policy.py`.

```python
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class ReplayPolicy:
    def __init__(self, trace_path: Path):
        self.trace = json.loads(trace_path.read_text(encoding="utf-8"))
        self.index = 0
        self.last_reason = "replay policy"

    def reset(self, task: dict[str, Any]) -> None:
        self.index = 0
        self.last_reason = "replay reset"

    def act(self, obs: Any, info: dict[str, Any] | None = None) -> str:
        if self.index >= len(self.trace):
            self.last_reason = "replay exhausted; done"
            return "done"
        action = self.trace[self.index]["action"]
        self.index += 1
        self.last_reason = f"replayed {action}"
        return action
```

Create `src/infenv/policies/keyboard_policy.py`.

```python
from __future__ import annotations

from typing import Any


KEYBOARD_MAP = {
    "a": "left",
    "d": "right",
    "w": "forward",
    " ": "pickup",
    "q": "drop",
    "e": "toggle",
    "": "done",
}


class KeyboardPolicy:
    def __init__(self):
        self.last_reason = "keyboard policy"

    def reset(self, task: dict[str, Any]) -> None:
        self.last_reason = "keyboard reset"

    def act(self, obs: Any, info: dict[str, Any] | None = None) -> str:
        key = input("action [a/d/w/space/q/e/enter]: ")
        action = KEYBOARD_MAP.get(key, "done")
        self.last_reason = f"keyboard selected {action}"
        return action
```

Create `src/infenv/policies/vision_stub.py`.

```python
from __future__ import annotations

from typing import Any


class VisionStubPolicy:
    def __init__(self):
        self.step = 0
        self.last_reason = None

    def reset(self, task: dict[str, Any]) -> None:
        self.step = 0
        self.last_reason = "vision stub reset"

    def act(self, obs: Any, info: dict[str, Any] | None = None) -> str:
        self.step += 1
        if self.step % 5 == 0:
            self.last_reason = "vision stub turns right periodically"
            return "right"
        self.last_reason = "vision stub moves forward"
        return "forward"
```

Create `src/infenv/policies/__init__.py`.

```python
from infenv.policies.keyboard_policy import KeyboardPolicy
from infenv.policies.llm_navigator import LLMNavigatorPolicy
from infenv.policies.mock_navigator import MockNavigatorPolicy
from infenv.policies.random_policy import RandomPolicy
from infenv.policies.replay_policy import ReplayPolicy
from infenv.policies.vision_stub import VisionStubPolicy

__all__ = [
    "KeyboardPolicy",
    "LLMNavigatorPolicy",
    "MockNavigatorPolicy",
    "RandomPolicy",
    "ReplayPolicy",
    "VisionStubPolicy",
]
```

Acceptance:

```bash
uv run pytest tests/test_llm_navigator.py tests/test_policies.py
```

---

# Phase 13: Artifacts

Create `src/infenv/artifacts.py`.

```python
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image
from pydantic import BaseModel


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: BaseModel | dict[str, Any] | list[Any]) -> None:
    ensure_dir(path.parent)
    if isinstance(payload, BaseModel):
        data = payload.model_dump(mode="json")
    else:
        data = payload
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def save_frame(path: Path, frame: Any) -> None:
    ensure_dir(path.parent)
    image = Image.fromarray(frame)
    image.save(path)


def write_summary(path: Path, *, title: str, fields: dict[str, Any]) -> None:
    lines = [f"# {title}", ""]
    for key, value in fields.items():
        lines.append(f"- **{key}**: {value}")
    lines.append("")
    write_text(path, "\n".join(lines))
```

Acceptance:

```bash
uv run pytest tests/test_artifacts.py
```

---

# Phase 14: Runner

Create `src/infenv/runner.py`.

Use `tqdm` through `infenv.progress.track`.

```python
from __future__ import annotations

from pathlib import Path
from typing import Any

from infenv.actions import action_name
from infenv.artifacts import ensure_dir, save_frame, write_json, write_summary
from infenv.observation_text import make_text_observation
from infenv.progress import track


class PolicyRunner:
    def __init__(
        self,
        env,
        policy,
        *,
        max_steps: int = 200,
        save_dir: Path | None = None,
        save_frames: bool = True,
        show_progress: bool = True,
    ):
        self.env = env
        self.policy = policy
        self.max_steps = max_steps
        self.save_dir = save_dir
        self.save_frames = save_frames
        self.show_progress = show_progress

    def run(self) -> dict[str, Any]:
        if self.save_dir is not None:
            ensure_dir(self.save_dir)

        obs, info = self.env.reset()
        self.policy.reset({"info": info, "mission": info.get("mission")})

        trace: list[dict[str, Any]] = []
        total_reward = 0.0
        terminated = False
        truncated = False
        last_action = None
        last_reward = None

        preview_saved = False
        if self.save_dir is not None:
            frame = self.env.render()
            if frame is not None:
                save_frame(self.save_dir / "preview.png", frame)
                preview_saved = True

        for step in track(
            range(self.max_steps),
            total=self.max_steps,
            desc="navigating",
            disable=not self.show_progress,
        ):
            observation_text = make_text_observation(
                obs,
                info,
                last_action=last_action,
                last_reward=last_reward,
                step=step,
            )

            action = self.policy.act(obs, info=info)
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward

            frame_path = None
            if self.save_dir is not None and self.save_frames:
                frame = self.env.render()
                if frame is not None:
                    frame_path = self.save_dir / "frames" / f"{step:06d}.png"
                    save_frame(frame_path, frame)

            reason = getattr(self.policy, "last_reason", None)

            trace.append(
                {
                    "step": step,
                    "observation_text": observation_text,
                    "action": action_name(action),
                    "llm_reason": reason,
                    "reward": reward,
                    "terminated": terminated,
                    "truncated": truncated,
                    "info": _json_safe_info(info),
                    "frame_path": str(frame_path) if frame_path is not None else None,
                }
            )

            last_action = action_name(action)
            last_reward = reward

            if terminated or truncated:
                break

        result = {
            "steps": len(trace),
            "total_reward": total_reward,
            "terminated": terminated,
            "truncated": truncated,
            "trace": trace,
            "preview_saved": preview_saved,
        }

        if self.save_dir is not None:
            write_json(self.save_dir / "trace.json", trace)
            write_json(self.save_dir / "run_result.json", result)
            write_summary(
                self.save_dir / "summary.md",
                title="InfEnv Agent Run",
                fields={
                    "mission": info.get("mission"),
                    "env_id": info.get("env_id"),
                    "template": info.get("template"),
                    "steps": len(trace),
                    "total_reward": total_reward,
                    "terminated": terminated,
                    "truncated": truncated,
                },
            )

        return result


def _json_safe_info(info: dict[str, Any]) -> dict[str, Any]:
    safe = {}
    for key, value in info.items():
        try:
            json.dumps(value)
            safe[key] = value
        except Exception:
            safe[key] = str(value)
    return safe
```

Add missing import:

```python
import json
```

Acceptance:

```bash
uv run pytest tests/test_runner.py
```

---

# Phase 15: Agent harness

Create `src/infenv/agent_loop.py`.

```python
from __future__ import annotations

from pathlib import Path

from infenv.artifacts import write_json, write_text
from infenv.compiler import compile_task
from infenv.llm import make_llm_client
from infenv.planner import make_planner
from infenv.policies.llm_navigator import LLMNavigatorPolicy
from infenv.policies.mock_navigator import MockNavigatorPolicy
from infenv.runner import PolicyRunner
from infenv.runtime import MiniGridRuntime
from infenv.specs import AgentRunConfig


class AgentHarness:
    def run(self, config: AgentRunConfig, *, save_dir: Path) -> dict:
        save_dir.mkdir(parents=True, exist_ok=True)

        planner_llm = make_llm_client(config.llm_provider, config.planner_model)
        planner = make_planner(config.llm_provider, planner_llm)

        task = planner.plan(config.prompt, seed=config.seed)
        resolved = compile_task(task)

        write_text(save_dir / "command.txt", config.prompt + "\n")
        write_json(save_dir / "task_spec.json", task)
        write_json(save_dir / "resolved_env_spec.json", resolved)

        env = MiniGridRuntime(resolved, obs_mode=config.obs_mode)

        navigator_llm = make_llm_client(config.llm_provider, config.navigator_model)
        if config.llm_provider == "mock":
            policy = MockNavigatorPolicy()
        else:
            policy = LLMNavigatorPolicy(navigator_llm)

        try:
            runner = PolicyRunner(
                env,
                policy,
                max_steps=config.max_steps,
                save_dir=save_dir,
                save_frames=config.save_frames,
                show_progress=config.show_progress,
            )
            result = runner.run()
        finally:
            env.close()

        return {
            "task": task.model_dump(mode="json"),
            "resolved": resolved.model_dump(mode="json"),
            "run": result,
        }
```

Acceptance:

```bash
uv run python -m infenv agent \
  --prompt "make a door key task and navigate to the goal" \
  --llm-provider mock \
  --save-dir outputs/mock_demo
```

---

# Phase 16: Cyclopts CLI

Rewrite `src/infenv/cli.py` using **Cyclopts**, not argparse.

Commands:

```text
agent
parse
compile
generate
run
replay
batch
list-templates
list-envs
validate-agent
```

Create this structure:

```python
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal

import cyclopts

from infenv.agent_loop import AgentHarness
from infenv.artifacts import save_frame, write_json, write_text
from infenv.batch import run_batch
from infenv.catalog import list_env_ids, list_templates
from infenv.compiler import compile_task
from infenv.llm import make_llm_client
from infenv.planner import make_planner
from infenv.policies.llm_navigator import LLMNavigatorPolicy
from infenv.policies.mock_navigator import MockNavigatorPolicy
from infenv.policies.random_policy import RandomPolicy
from infenv.policies.replay_policy import ReplayPolicy
from infenv.policies.vision_stub import VisionStubPolicy
from infenv.runner import PolicyRunner
from infenv.runtime import MiniGridRuntime
from infenv.specs import AgentRunConfig, ResolvedEnvSpec, TaskSpec

app = cyclopts.App(help="LLM-first text-to-MiniGrid environment harness.")


@app.command
def agent(
    prompt: str,
    save_dir: Path,
    seed: int = 0,
    llm_provider: Literal["openai", "mock"] = "openai",
    planner_model: str = os.environ.get("INFENV_PLANNER_MODEL", "gpt-5.5"),
    navigator_model: str = os.environ.get("INFENV_NAVIGATOR_MODEL", "gpt-5.5"),
    max_steps: int = 200,
    obs_mode: Literal["text", "symbolic", "rgb", "multimodal"] = "text",
    save_frames: bool = True,
    no_progress: bool = False,
):
    """Run the full LLM planner -> MiniGrid env -> LLM navigator loop."""
    config = AgentRunConfig(
        prompt=prompt,
        seed=seed,
        llm_provider=llm_provider,
        planner_model=planner_model,
        navigator_model=navigator_model,
        max_steps=max_steps,
        obs_mode=obs_mode,
        save_frames=save_frames,
        show_progress=not no_progress,
    )
    result = AgentHarness().run(config, save_dir=save_dir)
    print(f"done: {save_dir}")
    print(f"env: {result['resolved']['env_id']}")


@app.command
def parse(
    prompt: str,
    seed: int = 0,
    llm_provider: Literal["openai", "mock"] = "openai",
    planner_model: str = os.environ.get("INFENV_PLANNER_MODEL", "gpt-5.5"),
    json_output: bool = False,
):
    """Plan a text command into a TaskSpec."""
    llm = make_llm_client(llm_provider, planner_model)
    planner = make_planner(llm_provider, llm)
    task = planner.plan(prompt, seed=seed)

    if json_output:
        print(task.model_dump_json(indent=2))
    else:
        print(f"template: {task.template}")
        print(f"mission: {task.mission}")


@app.command(name="compile")
def compile_command(
    prompt: str,
    seed: int = 0,
    llm_provider: Literal["openai", "mock"] = "openai",
    planner_model: str = os.environ.get("INFENV_PLANNER_MODEL", "gpt-5.5"),
    json_output: bool = False,
):
    """Compile a text command into a concrete MiniGrid env spec."""
    llm = make_llm_client(llm_provider, planner_model)
    planner = make_planner(llm_provider, llm)
    task = planner.plan(prompt, seed=seed)
    resolved = compile_task(task)

    if json_output:
        print(resolved.model_dump_json(indent=2))
    else:
        print(f"env_id: {resolved.env_id}")
        print(f"template: {resolved.template}")


@app.command
def list_templates_command():
    """List supported text-level templates."""
    for name in list_templates():
        print(name)


@app.command
def list_envs():
    """List MiniGrid env IDs known to the catalog."""
    for env_id in list_env_ids():
        print(env_id)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
```

Important: Cyclopts command names may derive from function names. Ensure the public commands are exactly:

```text
list-templates
list-envs
```

Use `@app.command(name="list-templates")` if needed.

Create `src/infenv/__main__.py`.

```python
from infenv.cli import main

if __name__ == "__main__":
    main()
```

Acceptance:

```bash
uv run python -m infenv --help
uv run python -m infenv agent --help
uv run python -m infenv list-templates
uv run python -m infenv list-envs
```

---

# Phase 17: Generate command

Implement `generate` in the Cyclopts CLI.

Behavior:

```bash
uv run python -m infenv generate \
  --prompt "make a door key task" \
  --llm-provider mock \
  --save-dir outputs/env
```

Outputs:

```text
outputs/env/
  command.txt
  task_spec.json
  resolved_env_spec.json
  preview.png
```

Steps:

1. plan with LLM/mock planner;
2. compile to `ResolvedEnvSpec`;
3. instantiate env;
4. reset env;
5. render preview;
6. close env.

Add CLI command:

```python
@app.command
def generate(
    prompt: str,
    save_dir: Path,
    seed: int = 0,
    llm_provider: Literal["openai", "mock"] = "openai",
    planner_model: str = os.environ.get("INFENV_PLANNER_MODEL", "gpt-5.5"),
    obs_mode: Literal["text", "symbolic", "rgb", "multimodal"] = "text",
):
    """Generate environment artifacts without running navigation."""
    save_dir.mkdir(parents=True, exist_ok=True)

    llm = make_llm_client(llm_provider, planner_model)
    planner = make_planner(llm_provider, llm)
    task = planner.plan(prompt, seed=seed)
    resolved = compile_task(task)

    write_text(save_dir / "command.txt", prompt + "\n")
    write_json(save_dir / "task_spec.json", task)
    write_json(save_dir / "resolved_env_spec.json", resolved)

    env = MiniGridRuntime(resolved, obs_mode=obs_mode)
    try:
        env.reset()
        frame = env.render()
        if frame is not None:
            save_frame(save_dir / "preview.png", frame)
    finally:
        env.close()

    print(f"generated: {save_dir}")
    print(f"env: {resolved.env_id}")
```

---

# Phase 18: Run command

Implement `run`.

Supported:

```bash
uv run python -m infenv run \
  --resolved-env-spec outputs/env/resolved_env_spec.json \
  --policy llm \
  --llm-provider mock \
  --save-dir outputs/run
```

```bash
uv run python -m infenv run \
  --env-id MiniGrid-FourRooms-v0 \
  --policy random \
  --save-dir outputs/fourrooms
```

Policies:

```text
llm
mock
random
keyboard
vision_stub
replay
```

Create helper:

```python
def make_policy(
    policy: str,
    *,
    env,
    llm_provider: str,
    model: str,
    trace_path: Path | None = None,
):
    if policy == "random":
        return RandomPolicy(env.action_space)
    if policy == "mock":
        return MockNavigatorPolicy()
    if policy == "llm":
        if llm_provider == "mock":
            return MockNavigatorPolicy()
        return LLMNavigatorPolicy(make_llm_client(llm_provider, model))
    if policy == "vision_stub":
        return VisionStubPolicy()
    if policy == "replay":
        if trace_path is None:
            raise ValueError("replay policy requires trace_path")
        return ReplayPolicy(trace_path)
    raise ValueError(f"unknown policy: {policy}")
```

---

# Phase 19: Replay command

Replay command:

```bash
uv run python -m infenv replay \
  --resolved-env-spec outputs/env/resolved_env_spec.json \
  --trace outputs/run/trace.json \
  --save-dir outputs/replay
```

It should:

1. load env spec;
2. load trace actions;
3. run `ReplayPolicy`;
4. save `trace.json` for replay run;
5. save frames if enabled;
6. write summary.

Use tqdm via runner.

---

# Phase 20: Validate-agent

Create `src/infenv/validate_agent.py`.

Validation should check the harness, not old geometry.

Checks:

```text
prompt_planned
task_schema_valid
compiled_to_env
env_reset
env_step
env_render
navigator_action_valid
trace_saved
summary_saved
```

Implement:

```python
from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from infenv.agent_loop import AgentHarness
from infenv.specs import AgentRunConfig


class ValidationCheck(BaseModel):
    name: str
    passed: bool
    message: str


class ValidationReport(BaseModel):
    valid: bool
    checks: list[ValidationCheck] = Field(default_factory=list)


def validate_agent_run(
    *,
    prompt: str,
    save_dir: Path,
    llm_provider: str = "mock",
    max_steps: int = 10,
    show_progress: bool = False,
) -> ValidationReport:
    checks: list[ValidationCheck] = []

    try:
        config = AgentRunConfig(
            prompt=prompt,
            llm_provider=llm_provider,
            max_steps=max_steps,
            show_progress=show_progress,
        )
        AgentHarness().run(config, save_dir=save_dir)
        checks.append(ValidationCheck(name="agent_run", passed=True, message="agent run completed"))
    except Exception as exc:
        checks.append(ValidationCheck(name="agent_run", passed=False, message=str(exc)))

    expected_files = [
        "command.txt",
        "task_spec.json",
        "resolved_env_spec.json",
        "trace.json",
        "summary.md",
    ]

    for filename in expected_files:
        path = save_dir / filename
        checks.append(
            ValidationCheck(
                name=f"artifact:{filename}",
                passed=path.exists(),
                message="exists" if path.exists() else "missing",
            )
        )

    return ValidationReport(valid=all(check.passed for check in checks), checks=checks)
```

CLI:

```bash
uv run python -m infenv validate-agent \
  --prompt "make a lava gap task and navigate to the goal" \
  --llm-provider mock \
  --save-dir outputs/validate \
  --no-progress
```

---

# Phase 21: Batch with tqdm

Create/rewrite `src/infenv/batch.py`.

Input file:

```yaml
- name: door_key
  prompt: "Create a locked room with a red key, a red door, and a goal behind the door. Navigate to the goal."

- name: lava_gap
  prompt: "Create a lava gap environment where the agent must cross safely and reach the goal."

- name: dynamic_obstacles
  prompt: "Create a room with moving obstacles. Navigate to the goal while avoiding them."

- name: fetch
  prompt: "Create a room with several objects. Pick up the target object."

- name: put_near
  prompt: "Create a task where the agent must put one object near another object."

- name: memory
  prompt: "Create a memory task where the agent must remember the cue and choose the matching target."

- name: four_rooms
  prompt: "Create a four rooms environment and navigate to the goal."
```

Save as `prompts/challenge_prompts.yaml`.

Batch implementation should:

1. load YAML;
2. create all `(prompt, seed)` jobs;
3. use `track(..., desc="batch")`;
4. run `AgentHarness` for each job;
5. aggregate metrics;
6. save summary.

Command:

```bash
uv run python -m infenv batch \
  --prompts prompts/challenge_prompts.yaml \
  --seeds 0 1 2 \
  --policy llm \
  --llm-provider mock \
  --save-dir outputs/batch_mock
```

Quiet mode:

```bash
uv run python -m infenv batch \
  --prompts prompts/challenge_prompts.yaml \
  --seeds 0 1 2 \
  --policy llm \
  --llm-provider mock \
  --save-dir outputs/batch_mock \
  --no-progress
```

Metrics:

```text
num_prompts
num_runs
parse_success_rate
compile_success_rate
env_reset_success_rate
action_valid_rate
terminated_rate
truncated_rate
avg_steps
avg_reward
artifact_success_rate
```

Outputs:

```text
outputs/batch_mock/
  results.json
  summary.md
  runs/
    door_key_seed_0/
    lava_gap_seed_0/
    ...
```

---

# Phase 22: Reviewer demo with tqdm

Rewrite `scripts/reviewer_demo.py`.

Requirements:

```bash
uv run python scripts/reviewer_demo.py --llm-provider mock
uv run python scripts/reviewer_demo.py --llm-provider mock --no-progress
```

It should run:

1. DoorKey prompt.
2. Lava crossing prompt.
3. Dynamic obstacles prompt.
4. Direct env ID `MiniGrid-FourRooms-v0`.

Use tqdm:

```python
from infenv.progress import track

for demo in track(demos, total=len(demos), desc="reviewer demo", disable=no_progress):
    ...
```

Output should look like:

```text
Reviewer demo complete.

Runs:
- doorkey: env=MiniGrid-DoorKey-8x8-v0, steps=..., artifacts=outputs/reviewer_demo/doorkey
- lava: env=MiniGrid-LavaCrossingS9N1-v0, steps=..., artifacts=outputs/reviewer_demo/lava
- dynamic: env=MiniGrid-Dynamic-Obstacles-8x8-v0, steps=..., artifacts=outputs/reviewer_demo/dynamic
- fourrooms: env=MiniGrid-FourRooms-v0, steps=..., artifacts=outputs/reviewer_demo/fourrooms
```

Exit code `0` if all runs reset, step, render, and write artifacts.

---

# Phase 23: Codex / Claude Code support

Create `AGENTS.md`.

````markdown
# Agent Instructions

This repo is an LLM-first environment construction and navigation harness.

It uses MiniGrid as the 2D game engine. InfEnv provides:

- text command -> LLM TaskSpec
- TaskSpec -> MiniGrid environment
- LLM navigator -> actions
- trace / frames / summary artifacts

## Setup

```bash
uv sync --extra llm
```

## Offline smoke demo

```bash
uv run python -m infenv agent \
  --prompt "make a door key task with a locked red door, a red key, and a goal behind the door. Navigate to the goal." \
  --llm-provider mock \
  --save-dir outputs/mock_demo \
  --no-progress
```

## Real LLM demo

```bash
OPENAI_API_KEY=... uv run python -m infenv agent \
  --prompt "make a door key task with a locked red door, a red key, and a goal behind the door. Navigate to the goal." \
  --save-dir outputs/llm_demo
```

## Reviewer demo

```bash
uv run python scripts/reviewer_demo.py --llm-provider mock --no-progress
```

## Tests

```bash
uv run pytest
```
````

Create `.env.example`.

```bash
OPENAI_API_KEY=
OPENAI_BASE_URL=
INFENV_PLANNER_MODEL=gpt-5.5
INFENV_NAVIGATOR_MODEL=gpt-5.5
SDL_VIDEODRIVER=dummy
UV_CACHE_DIR=.uv-cache
INFENV_NO_PROGRESS=0
```

Create `scripts/codex_demo.sh`.

```bash
#!/usr/bin/env bash
set -euo pipefail

export SDL_VIDEODRIVER="${SDL_VIDEODRIVER:-dummy}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-.uv-cache}"

uv sync --extra llm

uv run python -m infenv agent \
  --prompt "make a door key task with a locked red door, a red key, and a goal behind the door. Navigate to the goal." \
  --llm-provider "${INFENV_LLM_PROVIDER:-mock}" \
  --save-dir outputs/codex_demo \
  --no-progress
```

Make executable:

```bash
chmod +x scripts/codex_demo.sh
```

---

# Phase 24: Tests

Tests must not require OpenAI. Use mock provider.

Required files:

```text
tests/test_specs.py
tests/test_llm_mock.py
tests/test_planner_mock.py
tests/test_catalog.py
tests/test_compiler.py
tests/test_runtime.py
tests/test_observation_text.py
tests/test_actions.py
tests/test_progress.py
tests/test_llm_navigator.py
tests/test_runner.py
tests/test_agent_loop.py
tests/test_artifacts.py
tests/test_cli.py
tests/test_batch.py
tests/test_reviewer_demo.py
```

Key tests:

```python
def test_agent_command_mock_runs_end_to_end(tmp_path):
    from infenv.cli import app

    app([
        "agent",
        "--prompt", "make a door key task and navigate to the goal",
        "--llm-provider", "mock",
        "--save-dir", str(tmp_path),
        "--max-steps", "10",
        "--no-progress",
    ])

    assert (tmp_path / "task_spec.json").exists()
    assert (tmp_path / "resolved_env_spec.json").exists()
    assert (tmp_path / "trace.json").exists()
    assert (tmp_path / "summary.md").exists()
```

```python
def test_compile_lava_prompt_to_minigrid_env():
    from infenv.compiler import compile_task
    from infenv.specs import TaskSpec

    task = TaskSpec(
        prompt="make a lava crossing task",
        mission="make a lava crossing task",
        template="crossing",
    )
    resolved = compile_task(task)
    assert "Crossing" in resolved.env_id or "Lava" in resolved.env_id
```

```python
def test_runtime_reset_step_render():
    from infenv.compiler import compile_task
    from infenv.runtime import MiniGridRuntime
    from infenv.specs import TaskSpec

    task = TaskSpec(prompt="empty", mission="empty", template="empty")
    spec = compile_task(task)
    env = MiniGridRuntime(spec)
    try:
        obs, info = env.reset()
        obs, reward, terminated, truncated, info = env.step("forward")
        frame = env.render()
        assert frame is not None
    finally:
        env.close()
```

```python
def test_observation_text_contains_mission_and_valid_actions():
    from infenv.observation_text import make_text_observation

    text = make_text_observation(
        obs={},
        info={"mission": "reach the goal", "env_id": "x", "template": "empty"},
    )
    assert "Mission: reach the goal" in text
    assert "Valid actions:" in text
```

```python
def test_track_iterates_without_progress():
    from infenv.progress import track

    assert list(track([1, 2, 3], disable=True)) == [1, 2, 3]
```

---

# Phase 25: README rewrite

Rewrite README around this identity:

```markdown
# InfEnv

InfEnv is an LLM-first agent harness for constructing and navigating playable 2D environments from text commands.

It uses MiniGrid as the game engine. InfEnv provides the harness:

- text command -> LLM TaskSpec
- TaskSpec -> MiniGrid environment
- LLM navigator -> actions
- trace / frames / replay / batch artifacts
- Codex/Claude Code runnable demo
```

Main demo:

```bash
uv run python -m infenv agent \
  --prompt "make a door key task with a red locked door, a red key, and a goal behind the door. Navigate to the goal." \
  --llm-provider mock \
  --save-dir outputs/mock_demo
```

Quiet Codex demo:

```bash
uv run python -m infenv agent \
  --prompt "make a door key task with a red locked door, a red key, and a goal behind the door. Navigate to the goal." \
  --llm-provider mock \
  --save-dir outputs/mock_demo \
  --no-progress
```

Real LLM demo:

```bash
OPENAI_API_KEY=... uv run python -m infenv agent \
  --prompt "make a door key task with a red locked door, a red key, and a goal behind the door. Navigate to the goal." \
  --save-dir outputs/llm_demo
```

Reviewer demo:

```bash
uv run python scripts/reviewer_demo.py --llm-provider mock
```

Batch:

```bash
uv run python -m infenv batch \
  --prompts prompts/challenge_prompts.yaml \
  --seeds 0 1 2 \
  --policy llm \
  --llm-provider mock \
  --save-dir outputs/batch_mock
```

---

# Final acceptance checklist

The implementation is complete only when these commands work:

```bash
uv sync --extra llm
```

```bash
uv run python -c "import cyclopts, tqdm, gymnasium, minigrid; print('ok')"
```

```bash
uv run pytest
```

```bash
uv run python -m infenv --help
```

```bash
uv run python -m infenv list-templates
```

```bash
uv run python -m infenv list-envs
```

```bash
uv run python -m infenv parse \
  --prompt "make a lava crossing task" \
  --llm-provider mock \
  --json-output
```

```bash
uv run python -m infenv compile \
  --prompt "make a dynamic obstacle task" \
  --llm-provider mock \
  --json-output
```

```bash
uv run python -m infenv generate \
  --prompt "make a door key task" \
  --llm-provider mock \
  --save-dir outputs/generated_env
```

```bash
uv run python -m infenv agent \
  --prompt "make a door key task with a red locked door, a red key, and a goal behind the door. Navigate to the goal." \
  --llm-provider mock \
  --save-dir outputs/mock_demo
```

```bash
uv run python -m infenv agent \
  --prompt "make a door key task and navigate to the goal" \
  --llm-provider mock \
  --save-dir outputs/mock_demo_quiet \
  --no-progress
```

```bash
uv run python -m infenv run \
  --env-id MiniGrid-FourRooms-v0 \
  --policy random \
  --save-dir outputs/fourrooms_random
```

```bash
uv run python scripts/reviewer_demo.py --llm-provider mock
```

```bash
uv run python scripts/reviewer_demo.py --llm-provider mock --no-progress
```

```bash
uv run python -m infenv batch \
  --prompts prompts/challenge_prompts.yaml \
  --seeds 0 1 2 \
  --policy llm \
  --llm-provider mock \
  --save-dir outputs/batch_mock
```

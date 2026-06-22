"""LLM-backed environment planner."""

from __future__ import annotations

from infenv.llm import LLMClient
from infenv.llm import StructuredOutputAttempt
from infenv.llm import complete_structured_output
from infenv.llm import planner_max_attempts
from infenv.llm import _extract_colors
from infenv.llm import _extract_command
from infenv.llm import _infer_scene_features
from infenv.llm import _extract_object_types
from infenv.llm import _infer_task_shape
from infenv.compiler import extract_requested_dimensions
from infenv.specs import GoalSpec
from infenv.specs import TaskSpec


PLANNER_SYSTEM_PROMPT = """
You are a JSON-only compiler for an agent harness.

Convert the command into exactly one TaskSpec JSON object. The JSON object is consumed
directly by software, so any prose, markdown, code fences, comments, Python, shell commands,
or explanation is invalid.

Hard output rules:
- The first character of your response must be "{".
- The last character of your response must be "}".
- Return no text before or after the JSON object.
- Do not describe how to create or run a MiniGrid environment.
- Do not include sample layouts, scripts, installation instructions, or reasoning.

Supported template values:
custom, empty, door_key, unlock, unlock_pickup, blocked_unlock_pickup, key_corridor,
locked_room, four_rooms, multi_room, goto_object, goto_door, fetch, put_near,
red_blue_door, lava_gap, crossing, dynamic_obstacles, memory, playground.

Selection rules:
- Use backend="minigrid".
- Prefer stock MiniGrid templates.
- Set env_id only when the user explicitly names a MiniGrid environment ID.
- Set use_custom_layout=false unless no stock template can reasonably express the command.
- Set requires_navigation=true unless the user only asks to generate a scene.
- Preserve the user command as prompt and mission.
- Use the supplied seed exactly.
- If the command includes explicit dimensions like 9x9, preserve them in size/width/height.
- If no stock MiniGrid env_id matches the requested dimensions, prefer a custom layout.
""".strip()


PLANNER_JSON_SKELETON = """
Return a JSON object with this shape:
{
  "prompt": "<original command>",
  "mission": "<original command or concise playable mission>",
  "backend": "minigrid",
  "template": "<one supported template>",
  "env_id": null,
  "seed": <integer seed>,
  "difficulty": 1,
  "size": null,
  "width": null,
  "height": null,
  "num_rooms": null,
  "num_objects": null,
  "num_distractors": 0,
  "num_obstacles": 0,
  "colors": [],
  "object_types": [],
  "features": [],
  "goal": {"kind": "freeform", "text": "<original command>"},
  "requires_navigation": true,
  "use_custom_layout": false,
  "custom_layout_hint": null
}
""".strip()


class LLMEnvironmentPlanner:
    """Planner that delegates to a real LLM client."""

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def plan(self, prompt: str, *, seed: int = 0) -> TaskSpec:
        task = complete_structured_output(
            self.llm,
            component="planner",
            expected_type="TaskSpec",
            system=PLANNER_SYSTEM_PROMPT,
            prompt=_planner_user_prompt(prompt, seed=seed),
            schema=TaskSpec.model_json_schema(),
            validator=TaskSpec.model_validate,
            max_attempts=planner_max_attempts(),
            local_repair=lambda failure: _salvage_task_spec(
                prompt=prompt,
                seed=seed,
                failure=failure,
            ),
        )
        return _normalize_task(task, prompt=prompt, seed=seed)


class MockEnvironmentPlanner:
    """Planner used for offline smoke tests and deterministic demos."""

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def plan(self, prompt: str, *, seed: int = 0) -> TaskSpec:
        task = complete_structured_output(
            self.llm,
            component="planner",
            expected_type="TaskSpec",
            system=PLANNER_SYSTEM_PROMPT,
            prompt=_planner_user_prompt(prompt, seed=seed),
            schema=TaskSpec.model_json_schema(),
            validator=TaskSpec.model_validate,
            max_attempts=planner_max_attempts(),
            local_repair=lambda failure: _salvage_task_spec(
                prompt=prompt,
                seed=seed,
                failure=failure,
            ),
        )
        return _normalize_task(task, prompt=prompt, seed=seed, force_mission=True)


def make_planner(provider: str, llm: LLMClient):
    """Return the appropriate planner implementation for the provider."""

    if provider == "mock":
        return MockEnvironmentPlanner(llm)
    return LLMEnvironmentPlanner(llm)


def _normalize_task(
    task: TaskSpec,
    *,
    prompt: str,
    seed: int,
    force_mission: bool = False,
) -> TaskSpec:
    mission = prompt if force_mission or not task.mission else task.mission
    requested_width, requested_height = extract_requested_dimensions(prompt)
    inferred_features = _infer_scene_features(prompt)
    updates: dict[str, object] = {
        "prompt": prompt,
        "mission": mission,
        "seed": seed,
    }
    if inferred_features:
        updates["features"] = inferred_features
        if len(inferred_features) > 1:
            updates["template"] = "custom"
            updates["use_custom_layout"] = True
            updates["custom_layout_hint"] = prompt
        elif task.template == "empty" and task.env_id is None:
            inferred_template, _, _, _ = _infer_task_shape(prompt)
            if inferred_template != "empty":
                updates["template"] = inferred_template
                if inferred_template == "custom":
                    updates["use_custom_layout"] = True
                    updates["custom_layout_hint"] = prompt
    if requested_width is not None or requested_height is not None:
        if requested_width is not None and requested_height is None:
            requested_height = requested_width
        if requested_height is not None and requested_width is None:
            requested_width = requested_height
        updates["width"] = requested_width
        updates["height"] = requested_height
        updates["size"] = requested_width if requested_width == requested_height else None
    normalized_template = updates.get("template", task.template)
    if normalized_template == "put_near" and (task.goal is None or task.goal.kind == "freeform"):
        updates["goal"] = GoalSpec(
            kind="put_near",
            target="object placement",
            text="Put one object near another object.",
        )
    return task.model_copy(update=updates)


def _planner_user_prompt(prompt: str, *, seed: int) -> str:
    return (
        f"seed={seed}\n"
        f"command={prompt}\n\n"
        "Compile this command into TaskSpec JSON only. "
        "Do not answer conversationally.\n\n"
        f"{PLANNER_JSON_SKELETON}"
    )


def _salvage_task_spec(
    *,
    prompt: str,
    seed: int,
    failure: StructuredOutputAttempt,
) -> TaskSpec | None:
    del failure
    command = _extract_command(prompt)
    template, size, env_id, difficulty = _infer_task_shape(command)
    if template == "empty" and env_id is None:
        return None
    use_custom_layout = template == "custom"

    task_payload = {
        "prompt": command,
        "mission": command,
        "backend": "minigrid",
        "template": template,
        "env_id": env_id,
        "seed": seed,
        "difficulty": difficulty,
        "size": size,
        "width": None,
        "height": None,
        "num_rooms": None,
        "num_objects": None,
        "num_distractors": 0,
        "num_obstacles": 0,
        "colors": _extract_colors(command.lower()),
        "object_types": _extract_object_types(command.lower()),
        "features": _infer_scene_features(command),
        "goal": (
            {
                "kind": "put_near",
                "target": "object placement",
                "text": "Put one object near another object.",
            }
            if template == "put_near"
            else {"kind": "freeform", "text": command}
        ),
        "requires_navigation": True,
        "use_custom_layout": use_custom_layout,
        "custom_layout_hint": command if use_custom_layout else None,
    }
    return TaskSpec.model_validate(task_payload)

"""Hybrid LLM-backed navigator with local MiniGrid execution."""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel
from pydantic import Field
from pydantic import field_validator

from infenv.actions import VALID_ACTION_NAMES
from infenv.llm import LLMClient
from infenv.llm import StructuredOutputAttempt
from infenv.llm import StructuredOutputError
from infenv.llm import complete_structured_output
from infenv.observation_text import make_navigator_prompt


NAVIGATOR_SYSTEM_PROMPT = """
You control an agent in a 2D MiniGrid environment.

Read the current state and choose exactly one primitive MiniGrid action for the next step.
The state summary includes absolute coordinates, the cell directly in front of the agent,
the current carrying item, relevant objects, and the task goal metadata.

Allowed actions: left, right, forward, pickup, drop, toggle, done.

Hard output rules:
- The first character of your response must be "{".
- The last character of your response must be "}".
- Return no markdown, prose, code fences, or commentary.
- Do not return a macro plan or multi-step sequence.

Return only JSON:
{"action": "...", "reason": "...", "intent": "..."}
""".strip()

LOCAL_TEMPLATES: set[str] = set()
DIR_TO_VEC = {
    0: (1, 0),
    1: (0, 1),
    2: (-1, 0),
    3: (0, -1),
}
PASSABLE_TYPES = {"goal"}
NAVIGATOR_PROMPT_TIERS = ("full_compact", "reduced", "minimal")


class NavigatorMacroResponse(BaseModel):
    """Structured LLM navigation response."""

    mode: str = "primitive"
    target: str | None = None
    action: str
    planned_actions: list[str] = Field(default_factory=list)
    max_actions: int = 1
    reason: str
    intent: str | None = None

    @field_validator("mode")
    @classmethod
    def _validate_mode(cls, value: str) -> str:
        mode = value.strip().lower()
        valid = {
            "primitive",
            "explore",
            "go_to_key",
            "go_to_object",
            "go_to_door",
            "unlock_door",
            "go_to_goal",
            "recover",
        }
        if mode not in valid:
            raise ValueError(f"unsupported navigator mode: {value}")
        return mode

    @field_validator("action")
    @classmethod
    def _validate_action(cls, value: str) -> str:
        action = value.strip().lower()
        if action not in VALID_ACTION_NAMES:
            raise ValueError(f"unsupported navigator action: {value}")
        return action

    @field_validator("planned_actions")
    @classmethod
    def _validate_planned_actions(cls, value: list[str]) -> list[str]:
        actions = [item.strip().lower() for item in value]
        invalid = [item for item in actions if item not in VALID_ACTION_NAMES]
        if invalid:
            raise ValueError(f"unsupported planned actions: {invalid}")
        return actions[:24]

    @field_validator("max_actions")
    @classmethod
    def _validate_max_actions(cls, value: int) -> int:
        return max(1, min(int(value), 24))


@dataclass(slots=True)
class GridObject:
    x: int
    y: int
    type: str
    color: str | None
    is_open: bool = False
    is_locked: bool = False
    can_pickup: bool = False


@dataclass(slots=True)
class NavigatorState:
    template: str
    mission: str
    env_mission: str
    env_id: str
    agent_position: tuple[int, int]
    direction: int
    carrying: str | None
    grid_width: int
    grid_height: int
    grid_cells: list[list[dict[str, Any] | None]]
    grid_objects: list[GridObject]
    front_position: tuple[int, int] | None
    front_cell: dict[str, Any] | None
    last_action: str | None
    last_reward: float | None


@dataclass(slots=True)
class MacroDecisionRecord:
    step_count: int
    source: str
    mode: str
    action: str
    target: str | None
    max_actions: int
    reason: str
    intent: str | None
    planned_actions: list[str]
    prompt_tier: str | None = None
    prompt_chars: int | None = None
    prompt_tokens: int | None = None


class LLMNavigatorPolicy:
    """Navigator that chooses one primitive MiniGrid action per LLM decision."""

    def __init__(
        self,
        llm: LLMClient,
        *,
        max_history: int = 8,
        macro_action_budget: int = 12,
        max_llm_calls: int = 200,
    ):
        self.llm = llm
        self.max_history = max_history
        self.macro_action_budget = macro_action_budget
        self.max_llm_calls = max_llm_calls
        self.history: list[dict[str, str]] = []
        self.last_reason: str | None = None
        self.last_intent: str | None = None
        self.current_mode: str | None = None
        self._llm_calls = 0
        self._last_action: str | None = None
        self._last_reward: float | None = None
        self._macro_trace: list[MacroDecisionRecord] = []
        self._last_prompt_tier: str | None = None
        self._last_prompt_chars: int | None = None
        self._last_prompt_tokens: int | None = None

    def reset(self, task: dict[str, Any]) -> None:
        self.history = []
        self.last_reason = None
        self.last_intent = None
        self.current_mode = None
        self._llm_calls = 0
        self._last_action = None
        self._last_reward = None
        self._macro_trace = []
        self._last_prompt_tier = None
        self._last_prompt_chars = None
        self._last_prompt_tokens = None

    def needs_remote_call(self, info: dict[str, Any] | None = None) -> bool:
        del info
        return self._llm_calls < self.max_llm_calls

    def act(self, obs: Any, info: dict[str, Any] | None = None) -> str:
        info = info or {}
        state = _state_from_info(
            info,
            last_action=self._last_action,
            last_reward=self._last_reward,
        )
        decision = self._request_macro_decision(obs, info, state)

        self.current_mode = decision.mode
        self.last_reason = decision.reason
        self.last_intent = decision.intent
        self._macro_trace.append(
            MacroDecisionRecord(
                step_count=int(info.get("step_count", 0) or 0),
                source="llm",
                mode=decision.mode,
                action=decision.action,
                target=decision.target,
                max_actions=decision.max_actions,
                reason=decision.reason,
                intent=decision.intent,
                planned_actions=[decision.action],
                prompt_tier=self._last_prompt_tier,
                prompt_chars=self._last_prompt_chars,
                prompt_tokens=self._last_prompt_tokens,
            )
        )

        action = decision.action
        self._record_action(action)
        return action

    def observe_transition(self, *, action: str, reward: float) -> None:
        self._last_action = action
        self._last_reward = reward

    def export_plan_trace(self) -> list[dict[str, Any]]:
        return [
            {
                "step_count": record.step_count,
                "source": record.source,
                "mode": record.mode,
                "action": record.action,
                "target": record.target,
                "max_actions": record.max_actions,
                "reason": record.reason,
                "intent": record.intent,
                "planned_actions": list(record.planned_actions),
                "prompt_tier": record.prompt_tier,
                "prompt_chars": record.prompt_chars,
                "prompt_tokens": record.prompt_tokens,
            }
            for record in self._macro_trace
        ]

    def _record_action(self, action: str) -> None:
        self.history.append(
            {
                "action": action,
                "reason": self.last_reason or "",
                "mode": self.current_mode or "",
            }
        )
        self.history = self.history[-self.max_history :]

    def _request_macro_decision(
        self,
        obs: Any,
        info: dict[str, Any],
        state: NavigatorState,
    ) -> NavigatorMacroResponse:
        del obs, state
        last_error: StructuredOutputError | None = None
        collected_attempts: list[StructuredOutputAttempt] = []

        for tier in NAVIGATOR_PROMPT_TIERS:
            prompt = self._build_prompt(info, detail_level=tier)
            prompt_chars = len(prompt)
            prompt_tokens = max(1, (prompt_chars + 3) // 4)
            self._last_prompt_tier = tier
            self._last_prompt_chars = prompt_chars
            self._last_prompt_tokens = prompt_tokens

            try:
                macro = complete_structured_output(
                    self.llm,
                    component="navigator",
                    expected_type="NavigatorMacroResponse",
                    system=NAVIGATOR_SYSTEM_PROMPT,
                    prompt=prompt,
                    schema=NavigatorMacroResponse.model_json_schema(),
                    validator=NavigatorMacroResponse.model_validate,
                    max_attempts=1,
                    local_repair=_salvage_navigation_macro,
                )
            except StructuredOutputError as exc:
                last_error = exc
                collected_attempts.extend(
                    _annotate_navigation_attempts(
                        exc.attempts,
                        prompt_tier=tier,
                        prompt_chars=prompt_chars,
                        prompt_tokens=prompt_tokens,
                    )
                )
                continue

            self._llm_calls += 1
            return macro

        if last_error is None:
            raise RuntimeError("navigator failed without producing an error")

        raise StructuredOutputError(
            component=last_error.component,
            expected_type=last_error.expected_type,
            model=last_error.model,
            client_label=last_error.client_label,
            attempts=collected_attempts or last_error.attempts,
        )

    def _build_execution_plan(
        self,
        state: NavigatorState,
        macro: NavigatorMacroResponse,
    ) -> list[str]:
        if macro.action is not None:
            return [macro.action]
        if macro.planned_actions:
            return list(macro.planned_actions)
        if state.template == "fetch":
            return _build_fetch_plan(
                state,
                mode=macro.mode,
                max_actions=min(macro.max_actions, self.macro_action_budget),
            )

        return _build_targeted_plan(
            state,
            mode=macro.mode,
            max_actions=min(macro.max_actions, self.macro_action_budget),
        )

    def _build_prompt(
        self,
        info: dict[str, Any],
        *,
        detail_level: str,
    ) -> str:
        state_text = make_navigator_prompt(
            None,
            info,
            last_action=self._last_action,
            last_reward=self._last_reward,
            step=info.get("step_count"),
            detail_level=detail_level,
        )
        history_limit = _history_limit_for_detail_level(detail_level)
        history_text = "\n".join(
            f"- mode={item['mode']}; action={item['action']}; reason={item['reason']}"
            for item in self.history[-history_limit:]
        )

        history_section = ""
        if history_limit > 0:
            history_section = (
                f"\n\nRecent macro/action history:\n{history_text or 'none'}\n\n"
                "Choose exactly one primitive MiniGrid action for the next step. "
                "If the previous action failed or made no progress, choose a different "
                "primitive action based on the current state."
            )
        else:
            history_section = (
                "\n\nChoose exactly one primitive MiniGrid action for the next step. "
                "Use the current state and task metadata only."
            )
        return f"{state_text}{history_section}".strip()


def _state_from_info(
    info: dict[str, Any],
    *,
    last_action: str | None,
    last_reward: float | None,
) -> NavigatorState:
    agent_position = info.get("agent_position")
    if not isinstance(agent_position, tuple):
        if isinstance(agent_position, list) and len(agent_position) == 2:
            agent_position = (int(agent_position[0]), int(agent_position[1]))
        else:
            agent_position = (0, 0)

    grid_objects = [
        GridObject(
            x=int(obj["x"]),
            y=int(obj["y"]),
            type=str(obj["type"]),
            color=obj.get("color"),
            is_open=bool(obj.get("is_open", False)),
            is_locked=bool(obj.get("is_locked", False)),
            can_pickup=bool(obj.get("can_pickup", False)),
        )
        for obj in info.get("grid_objects", [])
    ]

    return NavigatorState(
        template=str(info.get("template", "")),
        mission=str(info.get("mission", "")),
        env_mission=str(info.get("env_mission") or info.get("mission", "")),
        env_id=str(info.get("env_id", "")),
        agent_position=(int(agent_position[0]), int(agent_position[1])),
        direction=int(info.get("direction", 0)),
        carrying=info.get("carrying"),
        grid_width=int(info.get("grid_width", 0)),
        grid_height=int(info.get("grid_height", 0)),
        grid_cells=list(info.get("grid_cells", [])),
        grid_objects=grid_objects,
        front_position=tuple(info["front_position"]) if info.get("front_position") else None,
        front_cell=info.get("front_cell"),
        last_action=last_action,
        last_reward=last_reward,
    )


def _infer_local_macro(state: NavigatorState) -> NavigatorMacroResponse:
    if state.template == "fetch":
        return _infer_fetch_macro(state)

    closed_door = _find_first(state, "door", predicate=lambda obj: not obj.is_open)
    goal = _find_first(state, "goal")
    if state.carrying == "key":
        if closed_door is not None:
            return NavigatorMacroResponse(
                mode="primitive",
                target="door",
                action="toggle",
                reason="local helper suggests toggling the door",
                intent="unlock the door",
            )
        if goal is not None:
            return NavigatorMacroResponse(
                mode="primitive",
                target="goal",
                action="forward",
                reason="local helper suggests moving toward the goal",
                intent="move to goal",
            )

    key = _find_first(state, "key")
    if key is not None:
        return NavigatorMacroResponse(
            mode="primitive",
            target="key",
            action="pickup",
            reason="local helper suggests picking up the key",
            intent="pick up key",
        )

    if goal is not None:
        return NavigatorMacroResponse(
            mode="primitive",
            target="goal",
            action="forward",
            reason="local helper suggests moving toward the goal",
            intent="move to goal",
        )

    return NavigatorMacroResponse(
        mode="primitive",
        target=None,
        action="left",
        reason="local helper suggests a short recovery turn",
        intent="recover",
    )


def _infer_fetch_macro(state: NavigatorState) -> NavigatorMacroResponse:
    target = _fetch_target_object(state)
    if state.carrying is not None:
        return NavigatorMacroResponse(
            mode="primitive",
            target=state.carrying,
            action="done",
            reason="agent is already carrying an object; finish the fetch episode",
            intent="finish episode",
        )

    if target is not None:
        return NavigatorMacroResponse(
            mode="primitive",
            target=_object_label(target),
            action="pickup",
            reason=f"local helper suggests picking up the requested {_object_label(target)}",
            intent="pick up requested object",
        )

    pickup_object = _nearest_pickup_object(state)
    if pickup_object is not None:
        return NavigatorMacroResponse(
            mode="primitive",
            target=_object_label(pickup_object),
            action="pickup",
            reason=f"local helper suggests picking up the nearest object {_object_label(pickup_object)}",
            intent="pick up nearby object",
        )

    return NavigatorMacroResponse(
        mode="primitive",
        target=None,
        action="left",
        reason="local helper suggests a short recovery turn",
        intent="recover",
    )


def _build_door_key_plan(
    state: NavigatorState,
    *,
    mode: str,
    max_actions: int,
) -> list[str]:
    if mode == "go_to_key":
        key = _find_first(state, "key")
        if key is None:
            return _generic_macro_actions("recover", max_actions=max_actions)
        return _plan_interaction(state, key, interaction="pickup", max_actions=max_actions)

    if mode in {"go_to_door", "unlock_door"}:
        door = _find_first(state, "door", predicate=lambda obj: not obj.is_open)
        if door is None:
            return _generic_macro_actions("recover", max_actions=max_actions)
        return _plan_interaction(state, door, interaction="toggle", max_actions=max_actions)

    if mode == "go_to_goal":
        goal = _find_first(state, "goal")
        if goal is None:
            return _generic_macro_actions("recover", max_actions=max_actions)
        return _plan_path_to_position(
            state,
            target=(goal.x, goal.y),
            target_direction=None,
            final_action=None,
            max_actions=max_actions,
        )

    return _generic_macro_actions(mode, max_actions=max_actions)


def _build_targeted_plan(
    state: NavigatorState,
    *,
    mode: str,
    max_actions: int,
) -> list[str]:
    if mode == "go_to_key":
        key = _find_first(state, "key")
        if key is None:
            return _generic_macro_actions("recover", max_actions=max_actions)
        return _plan_interaction(state, key, interaction="pickup", max_actions=max_actions)

    if mode in {"go_to_door", "unlock_door"}:
        door = _find_first(state, "door", predicate=lambda obj: not obj.is_open)
        if door is None:
            return _generic_macro_actions("recover", max_actions=max_actions)
        return _plan_interaction(state, door, interaction="toggle", max_actions=max_actions)

    if mode == "go_to_object":
        target = _nearest_pickup_object(state)
        if target is None:
            return _generic_macro_actions("recover", max_actions=max_actions)
        return _plan_interaction(state, target, interaction="pickup", max_actions=max_actions)

    if mode == "go_to_goal":
        goal = _find_first(state, "goal")
        if goal is None:
            return _generic_macro_actions("recover", max_actions=max_actions)
        return _plan_path_to_position(
            state,
            target=(goal.x, goal.y),
            target_direction=None,
            final_action=None,
            max_actions=max_actions,
        )

    return _generic_macro_actions(mode, max_actions=max_actions)


def _build_fetch_plan(
    state: NavigatorState,
    *,
    mode: str,
    max_actions: int,
) -> list[str]:
    if state.carrying is not None:
        return ["done"]
    if mode == "go_to_object":
        target = _fetch_target_object(state) or _nearest_pickup_object(state)
        if target is None:
            return _generic_macro_actions("recover", max_actions=max_actions)
        return _plan_interaction(state, target, interaction="pickup", max_actions=max_actions)

    return _generic_macro_actions(mode, max_actions=max_actions)


def _plan_interaction(
    state: NavigatorState,
    target: GridObject,
    *,
    interaction: str,
    max_actions: int,
) -> list[str]:
    best_actions: list[str] | None = None
    for facing_direction, adjacent in _interaction_positions(target):
        cell = _cell_at(state, adjacent[0], adjacent[1])
        if not _is_walkable(cell):
            continue
        candidate = _plan_path_to_position(
            state,
            target=adjacent,
            target_direction=facing_direction,
            final_action=interaction,
            max_actions=max_actions,
            recover_on_failure=False,
        )
        if candidate and (best_actions is None or len(candidate) < len(best_actions)):
            best_actions = candidate
    if best_actions is None:
        return _generic_macro_actions("recover", max_actions=max_actions)
    return best_actions[:max_actions]


def _plan_path_to_position(
    state: NavigatorState,
    *,
    target: tuple[int, int],
    target_direction: int | None,
    final_action: str | None,
    max_actions: int,
    recover_on_failure: bool = True,
) -> list[str]:
    path = _shortest_path(state, start=state.agent_position, goal=target)
    if path is None:
        if recover_on_failure:
            return _generic_macro_actions("recover", max_actions=max_actions)
        return []

    actions: list[str] = []
    current_position = state.agent_position
    current_direction = state.direction
    for next_position in path[1:]:
        needed_direction = _direction_to(current_position, next_position)
        actions.extend(_turn_actions(current_direction, needed_direction))
        actions.append("forward")
        current_position = next_position
        current_direction = needed_direction

    if target_direction is not None:
        actions.extend(_turn_actions(current_direction, target_direction))
        current_direction = target_direction

    if final_action is not None:
        actions.append(final_action)

    return actions[:max_actions]


def _shortest_path(
    state: NavigatorState,
    *,
    start: tuple[int, int],
    goal: tuple[int, int],
) -> list[tuple[int, int]] | None:
    queue: deque[tuple[int, int]] = deque([start])
    parents: dict[tuple[int, int], tuple[int, int] | None] = {start: None}

    while queue:
        position = queue.popleft()
        if position == goal:
            break
        for neighbor in _neighbors(state, position):
            if neighbor in parents:
                continue
            parents[neighbor] = position
            queue.append(neighbor)

    if goal not in parents:
        return None

    path = [goal]
    while path[-1] != start:
        parent = parents[path[-1]]
        if parent is None:
            break
        path.append(parent)
    path.reverse()
    return path


def _neighbors(
    state: NavigatorState,
    position: tuple[int, int],
) -> list[tuple[int, int]]:
    result: list[tuple[int, int]] = []
    for dx, dy in DIR_TO_VEC.values():
        candidate = (position[0] + dx, position[1] + dy)
        cell = _cell_at(state, candidate[0], candidate[1])
        if _is_walkable(cell):
            result.append(candidate)
    return result


def _cell_at(
    state: NavigatorState,
    x: int,
    y: int,
) -> dict[str, Any] | None:
    if x < 0 or y < 0 or y >= len(state.grid_cells):
        return None
    row = state.grid_cells[y]
    if x >= len(row):
        return None
    return row[x]


def _is_walkable(cell: dict[str, Any] | None) -> bool:
    if cell is None:
        return True
    cell_type = str(cell.get("type", ""))
    if cell_type == "door":
        return bool(cell.get("is_open", False))
    if cell_type == "wall":
        return False
    return cell_type in PASSABLE_TYPES


def _interaction_positions(target: GridObject) -> list[tuple[int, tuple[int, int]]]:
    positions: list[tuple[int, tuple[int, int]]] = []
    for direction, (dx, dy) in DIR_TO_VEC.items():
        adjacent = (target.x - dx, target.y - dy)
        positions.append((direction, adjacent))
    return positions


def _direction_to(
    start: tuple[int, int],
    end: tuple[int, int],
) -> int:
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    for direction, vector in DIR_TO_VEC.items():
        if vector == (dx, dy):
            return direction
    raise ValueError(f"positions are not adjacent: {start} -> {end}")


def _turn_actions(current_direction: int, target_direction: int) -> list[str]:
    delta = (target_direction - current_direction) % 4
    if delta == 0:
        return []
    if delta == 1:
        return ["right"]
    if delta == 2:
        return ["right", "right"]
    return ["left"]


def _find_first(
    state: NavigatorState,
    object_type: str,
    *,
    predicate: Any | None = None,
) -> GridObject | None:
    for obj in state.grid_objects:
        if obj.type != object_type:
            continue
        if predicate is not None and not predicate(obj):
            continue
        return obj
    return None


def _fetch_target_object(state: NavigatorState) -> GridObject | None:
    target_color, target_type = _parse_fetch_target(state.env_mission)
    if target_type is None:
        return None
    return _find_first(
        state,
        target_type,
        predicate=lambda obj: (
            (target_color is None or obj.color == target_color) and obj.can_pickup
        ),
    )


def _nearest_pickup_object(state: NavigatorState) -> GridObject | None:
    pickup_objects = [obj for obj in state.grid_objects if obj.can_pickup]
    if not pickup_objects:
        return None
    return min(
        pickup_objects,
        key=lambda obj: abs(obj.x - state.agent_position[0]) + abs(obj.y - state.agent_position[1]),
    )


def _parse_fetch_target(mission: str) -> tuple[str | None, str | None]:
    lowered = mission.strip().lower()
    object_types = ("key", "ball", "box")
    colors = (
        "red",
        "green",
        "blue",
        "purple",
        "yellow",
        "grey",
        "orange",
        "brown",
        "pink",
        "white",
    )
    target_type = next((obj for obj in object_types if obj in lowered), None)
    target_color = next((color for color in colors if color in lowered), None)
    return target_color, target_type


def _object_label(obj: GridObject) -> str:
    if obj.color:
        return f"{obj.color} {obj.type}"
    return obj.type


def _generic_macro_actions(mode: str, *, max_actions: int) -> list[str]:
    if mode == "recover":
        return ["left", "forward"][:max_actions]
    if mode == "explore":
        return ["forward", "right"][:max_actions]
    if mode == "go_to_goal":
        return ["forward"][:max_actions]
    if mode == "unlock_door":
        return ["toggle"][:max_actions]
    return ["forward"][:max_actions]


def _salvage_navigation_macro(
    failure: StructuredOutputAttempt,
) -> NavigatorMacroResponse | None:
    if failure.raw_response is None:
        return None

    raw_text = failure.raw_response.strip()
    action_like = _salvage_navigation_action(failure)
    if action_like is not None:
        return NavigatorMacroResponse(
            mode="primitive",
            target=None,
            reason=action_like["reason"],
            action=action_like["action"],
            intent=None,
        )

    return None


def _salvage_navigation_action(failure: StructuredOutputAttempt) -> dict[str, str] | None:
    if failure.raw_response is None:
        return None

    raw_text = failure.raw_response.strip()
    lowered = raw_text.lower()

    bare_action = re.fullmatch(r'["\'`]?([a-z_]+)["\'`]?$', raw_text)
    if bare_action:
        candidate = bare_action.group(1)
        if candidate in VALID_ACTION_NAMES:
            return {"action": candidate, "reason": _truncate_reason(raw_text)}

    fenced_matches = [
        action for action in VALID_ACTION_NAMES if re.search(rf"`{re.escape(action)}`", lowered)
    ]
    if fenced_matches:
        return {"action": fenced_matches[-1], "reason": _truncate_reason(raw_text)}

    action_matches = list(
        re.finditer(
            r"(?:next\s+action|action)\*{0,2}\s*[:\-]\s*\*{0,2}\s*`?([a-z_]+)`?",
            lowered,
        )
    )
    if action_matches:
        candidate = action_matches[-1].group(1)
        if candidate in VALID_ACTION_NAMES:
            return {"action": candidate, "reason": _truncate_reason(raw_text)}
    return None


def _truncate_reason(text: str, *, limit: int = 240) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + "..."


def _history_limit_for_detail_level(detail_level: str) -> int:
    lowered = detail_level.strip().lower()
    if lowered == "minimal":
        return 0
    if lowered == "reduced":
        return 2
    return 6


def _annotate_navigation_attempts(
    attempts: list[StructuredOutputAttempt],
    *,
    prompt_tier: str,
    prompt_chars: int,
    prompt_tokens: int,
) -> list[StructuredOutputAttempt]:
    annotated: list[StructuredOutputAttempt] = []
    for attempt in attempts:
        annotated.append(
            StructuredOutputAttempt(
                attempt=attempt.attempt,
                mode=attempt.mode,
                error=attempt.error,
                raw_response=attempt.raw_response,
                prompt_tier=prompt_tier,
                prompt_chars=prompt_chars,
                prompt_tokens=prompt_tokens,
            )
        )
    return annotated

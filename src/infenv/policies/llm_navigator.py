"""LLM-backed navigator policy."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel
from pydantic import field_validator

from infenv.actions import VALID_ACTION_NAMES
from infenv.llm import LLMClient
from infenv.llm import complete_structured_output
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
    """Structured LLM navigation response."""

    action: str
    reason: str

    @field_validator("action")
    @classmethod
    def _validate_action(cls, value: str) -> str:
        action = value.strip().lower()
        if action not in VALID_ACTION_NAMES:
            raise ValueError(f"unsupported navigator action: {value}")
        return action


class LLMNavigatorPolicy:
    """Navigator that queries an LLM for each action."""

    def __init__(self, llm: LLMClient, *, max_history: int = 20):
        self.llm = llm
        self.max_history = max_history
        self.history: list[dict[str, str]] = []
        self.last_reason: str | None = None

    def reset(self, task: dict[str, Any]) -> None:
        del task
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

        response = complete_structured_output(
            self.llm,
            component="navigator",
            expected_type="NavigatorResponse",
            system=NAVIGATOR_SYSTEM_PROMPT,
            prompt=prompt,
            schema=NavigatorResponse.model_json_schema(),
            validator=NavigatorResponse.model_validate,
        )
        action = response.action
        self.last_reason = response.reason

        self.history.append({"action": action, "reason": self.last_reason})
        return action

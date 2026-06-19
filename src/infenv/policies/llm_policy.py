"""Text-policy wrapper for LLM-driven action selection."""

from __future__ import annotations

import json
import re
from typing import Any

from infenv.actions import GridAction
from infenv.actions import GridActionName
from infenv.openai_config import get_openai_base_url
from infenv.policies.base import Policy
from pydantic import BaseModel

VALID_ACTIONS: tuple[GridActionName, ...] = (
    "UP",
    "DOWN",
    "LEFT",
    "RIGHT",
    "PICKUP",
    "DROP",
    "TOGGLE",
    "WAIT",
)
SUPPORTED_PROVIDERS = {"mock", "openai"}


def parse_action(text: str) -> GridAction:
    """Parse a model response into a valid grid action."""
    normalized = text.upper()
    for action in VALID_ACTIONS:
        if re.search(rf"\b{re.escape(action)}\b", normalized):
            return GridAction(action)
    return GridAction("WAIT")


class LLMPolicy(Policy):
    """LLM-backed policy with a deterministic mock mode."""

    def __init__(
        self,
        provider: str = "mock",
        model: str = "gpt-5.5",
        mock_response: str = "WAIT",
        client: Any | None = None,
    ):
        normalized_provider = provider.strip().lower()
        if normalized_provider not in SUPPORTED_PROVIDERS:
            msg = f"unsupported LLM provider: {provider}"
            raise ValueError(msg)
        self.provider = normalized_provider
        self.model = model
        self.mock_response = mock_response
        self.client = client
        self.task: dict[str, object] = {}

    def reset(self, task: dict) -> None:
        self.task = dict(task)

    def act(self, obs):
        prompt = self._build_prompt(obs)

        if self.provider == "mock":
            return parse_action(self.mock_response)

        response_text = self._query_llm(prompt)
        return parse_action(response_text)

    def _build_prompt(self, obs) -> str:
        goal_text = self._goal_text()
        observation_text = self._observation_text(obs)
        return "\n".join(
            [
                "You are controlling an agent in a 2D gridworld.",
                "",
                "Goal:",
                goal_text,
                "",
                "Current observation:",
                observation_text,
                "",
                "Valid actions:",
                ", ".join(VALID_ACTIONS),
                "",
                "Return exactly one action from the valid actions.",
                "Do not explain.",
            ]
        )

    def _goal_text(self) -> str:
        goal = self.task.get("goal")
        if goal is None:
            return "Unknown goal."
        if isinstance(goal, str):
            return goal
        if isinstance(goal, BaseModel):
            goal = goal.model_dump()
        return json.dumps(goal, indent=2, default=str)

    def _observation_text(self, obs) -> str:
        if isinstance(obs, dict):
            return json.dumps(obs, indent=2, default=str)
        return str(obs)

    def _query_llm(self, prompt: str) -> str:
        if self.client is not None:
            response = self.client(prompt, model=self.model)
            return str(response)

        try:
            openai_module = __import__("openai")
        except ModuleNotFoundError as exc:  # pragma: no cover - runtime dependency path
            msg = "openai provider requires the openai package"
            raise RuntimeError(msg) from exc

        base_url = get_openai_base_url()
        if base_url is None:
            client = openai_module.OpenAI()
        else:
            client = openai_module.OpenAI(base_url=base_url)
        response = client.responses.create(
            model=self.model,
            input=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
        )
        text = getattr(response, "output_text", None)
        if text:
            return str(text)

        output = getattr(response, "output", [])
        if output:
            content = output[0].content[0].text
            return str(content)

        return "WAIT"

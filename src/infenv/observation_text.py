"""Convert MiniGrid observations to compact text for the navigator."""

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
    """Render a compact textual summary from an observation and info payload."""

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

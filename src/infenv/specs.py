"""Core task and run specifications for the InfEnv harness."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from infenv.llm import default_navigator_model
from infenv.llm import default_planner_model


class GoalSpec(BaseModel):
    """Semantic goal description produced by the planner."""

    model_config = ConfigDict(extra="forbid")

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
    """LLM-produced semantic task plan."""

    model_config = ConfigDict(extra="forbid")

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
    """Concrete runnable environment specification."""

    model_config = ConfigDict(extra="forbid")

    backend: Literal["minigrid"] = "minigrid"
    env_id: str | None = None
    kwargs: dict[str, Any] = Field(default_factory=dict)
    template: str
    mission: str
    seed: int
    render_mode: str = "rgb_array"
    task: TaskSpec


class AgentRunConfig(BaseModel):
    """Configuration for a complete agent harness run."""

    model_config = ConfigDict(extra="forbid")

    prompt: str
    seed: int = 0
    planner_model: str = Field(default_factory=default_planner_model)
    navigator_model: str = Field(default_factory=default_navigator_model)
    llm_provider: Literal["openai", "mock"] = "openai"
    max_steps: int = 200
    obs_mode: Literal["text", "symbolic", "rgb", "multimodal"] = "text"
    save_frames: bool = True
    show_progress: bool = True

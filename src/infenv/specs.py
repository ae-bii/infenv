"""Core task and run specifications for the InfEnv harness."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic import field_validator

from infenv.catalog import normalize_template_name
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

    @field_validator("kind", mode="before")
    @classmethod
    def _normalize_kind(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value


GoalSpec.model_rebuild()


class SceneObjectSpec(BaseModel):
    """One object placement inside a custom MiniGrid scene."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["wall", "goal", "lava", "key", "door", "ball", "box"]
    x: int
    y: int
    color: str | None = None
    is_locked: bool = False
    is_open: bool = False

    @field_validator("type", mode="before")
    @classmethod
    def _normalize_type(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value


class CustomSceneSpec(BaseModel):
    """Concrete scene description for a custom MiniGrid environment."""

    model_config = ConfigDict(extra="forbid")

    width: int
    height: int
    agent_pos: tuple[int, int] = (1, 1)
    agent_dir: int = 0
    max_steps: int | None = None
    objects: list[SceneObjectSpec] = Field(default_factory=list)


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
    features: list[str] = Field(default_factory=list)
    goal: GoalSpec | None = None
    requires_navigation: bool = True
    use_custom_layout: bool = False
    custom_layout_hint: str | None = None
    scene: CustomSceneSpec | None = None

    @field_validator("backend", mode="before")
    @classmethod
    def _normalize_backend(cls, value: object) -> object:
        if isinstance(value, str):
            return "".join(ch.lower() for ch in value if ch.isalnum())
        return value

    @field_validator("template")
    @classmethod
    def _normalize_template(cls, value: str) -> str:
        return normalize_template_name(value)

    @field_validator("features", mode="before")
    @classmethod
    def _normalize_features(cls, value: object) -> object:
        if value is None:
            return []
        if not isinstance(value, list):
            return value
        normalized: list[object] = []
        seen: set[str] = set()
        for item in value:
            if not isinstance(item, str):
                normalized.append(item)  # type: ignore[arg-type]
                continue
            feature = item.strip().lower().replace(" ", "_").replace("-", "_")
            if feature and feature not in seen:
                normalized.append(feature)
                seen.add(feature)
        return normalized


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
    scene: CustomSceneSpec | None = None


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

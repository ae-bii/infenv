"""Base types for InfEnv environment templates."""

from __future__ import annotations

from dataclasses import dataclass
from random import Random
from typing import Any
from typing import ClassVar
from typing import Protocol
from typing import TYPE_CHECKING
from typing import runtime_checkable

if TYPE_CHECKING:
    from infenv.schema import SceneSpec


@dataclass(frozen=True, slots=True)
class TemplateParams:
    """Common template parameters used by future TaskRequest plumbing."""

    width: int = 8
    height: int = 8
    difficulty: int = 1
    num_rooms: int = 1
    num_objects: int = 1
    num_distractors: int = 0
    num_obstacles: int = 0
    colors: tuple[str, ...] = ("red", "blue", "green", "yellow")
    object_types: tuple[str, ...] = ("key", "ball", "box")
    seed: int = 0


@runtime_checkable
class EnvironmentTemplate(Protocol):
    """Protocol implemented by every named template."""

    name: str
    description: str

    def generate(self, request: Any, rng: Random) -> SceneSpec:
        """Generate a scene specification for the given request."""


@dataclass(frozen=True, slots=True)
class TemplateBase:
    """Default implementation shared by stub template classes."""

    name: str
    description: str = ""

    def generate(self, request: Any, rng: Random) -> SceneSpec:
        del request, rng
        raise NotImplementedError(f"{self.name} template is not implemented yet")


class NamedTemplate(TemplateBase):
    """Small helper for concrete named template stubs."""

    template_name: ClassVar[str]
    template_description: ClassVar[str] = ""

    def __init__(self) -> None:
        super().__init__(name=self.template_name, description=self.template_description)

    def generate(self, request: Any, rng: Random) -> SceneSpec:
        from infenv.templates.engine import generate_template_scene

        del rng
        return generate_template_scene(request, template_name=self.template_name)

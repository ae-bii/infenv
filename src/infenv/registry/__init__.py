"""Registry-backed definitions for colors, objects, goals, and templates."""

from infenv.registry.colors import DEFAULT_COLORS
from infenv.registry.colors import is_known_color
from infenv.registry.colors import normalize_color
from infenv.registry.goals import GOAL_DEFS
from infenv.registry.goals import GoalDef
from infenv.registry.goals import get_goal_def
from infenv.registry.objects import OBJECT_DEFS
from infenv.registry.objects import ObjectDef
from infenv.registry.objects import get_object_def
from infenv.registry.objects import is_known_object_type
from infenv.templates.base import EnvironmentTemplate
from infenv.templates.base import NamedTemplate
from infenv.templates.base import TemplateBase
from infenv.templates.base import TemplateParams


def _templates_module():
    from infenv.registry import templates as templates_module

    return templates_module


def get_template(name: str) -> EnvironmentTemplate | None:
    """Return the registered template instance, if present."""
    return _templates_module().get_template(name)


def list_templates() -> tuple[str, ...]:
    """Return the registry order as a stable tuple of template names."""
    return _templates_module().list_templates()


def __getattr__(name: str):
    if name in {"TEMPLATE_REGISTRY", "TEMPLATE_NAMES", "TemplateDef"}:
        return getattr(_templates_module(), name)
    raise AttributeError(name)


__all__ = [
    "DEFAULT_COLORS",
    "GOAL_DEFS",
    "GoalDef",
    "EnvironmentTemplate",
    "OBJECT_DEFS",
    "ObjectDef",
    "NamedTemplate",
    "TemplateBase",
    "TemplateParams",
    "list_templates",
    "get_goal_def",
    "get_object_def",
    "get_template",
    "is_known_color",
    "is_known_object_type",
    "normalize_color",
]

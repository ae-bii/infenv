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
from infenv.registry.templates import TEMPLATE_NAMES
from infenv.registry.templates import TEMPLATE_REGISTRY
from infenv.registry.templates import TemplateDef
from infenv.registry.templates import list_templates
from infenv.registry.templates import get_template
from infenv.templates import EnvironmentTemplate
from infenv.templates import NamedTemplate
from infenv.templates import TemplateBase
from infenv.templates import TemplateParams

__all__ = [
    "DEFAULT_COLORS",
    "GOAL_DEFS",
    "GoalDef",
    "EnvironmentTemplate",
    "OBJECT_DEFS",
    "ObjectDef",
    "NamedTemplate",
    "TemplateBase",
    "TEMPLATE_REGISTRY",
    "TEMPLATE_NAMES",
    "TemplateDef",
    "TemplateParams",
    "list_templates",
    "get_goal_def",
    "get_object_def",
    "get_template",
    "is_known_color",
    "is_known_object_type",
    "normalize_color",
]

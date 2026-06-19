"""Template registry for future Minigrid-style generators."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TemplateDef:
    """Definition of a named environment template."""

    name: str
    description: str = ""


TEMPLATE_REGISTRY: dict[str, TemplateDef] = {}


def get_template(name: str) -> TemplateDef | None:
    """Return the registered template definition, if present."""
    return TEMPLATE_REGISTRY.get(name)

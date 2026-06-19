"""Empty room template scaffold."""

from __future__ import annotations

from infenv.templates.base import NamedTemplate


class EmptyTemplate(NamedTemplate):
    template_name = "empty"
    template_description = "Open room with a goal tile."

"""Goto-object template scaffold."""

from __future__ import annotations

from infenv.templates.base import NamedTemplate


class GoToObjectTemplate(NamedTemplate):
    template_name = "goto_object"
    template_description = "Place a target object and ask the agent to go to it."

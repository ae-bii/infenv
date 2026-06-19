"""Goto-door template scaffold."""

from __future__ import annotations

from infenv.templates.base import NamedTemplate


class GoToDoorTemplate(NamedTemplate):
    template_name = "goto_door"
    template_description = "Place colored doors and ask the agent to go to one."

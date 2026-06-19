"""Crossing template scaffold."""

from __future__ import annotations

from infenv.templates.base import NamedTemplate


class CrossingTemplate(NamedTemplate):
    template_name = "crossing"
    template_description = "A crossing task with one or more hazards."

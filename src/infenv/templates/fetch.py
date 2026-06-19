"""Fetch template scaffold."""

from __future__ import annotations

from infenv.templates.base import NamedTemplate


class FetchTemplate(NamedTemplate):
    template_name = "fetch"
    template_description = "Place objects and ask the agent to fetch one."

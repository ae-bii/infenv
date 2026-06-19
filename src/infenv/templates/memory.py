"""Memory template scaffold."""

from __future__ import annotations

from infenv.templates.base import NamedTemplate


class MemoryTemplate(NamedTemplate):
    template_name = "memory"
    template_description = "Remember an early cue and use it later."

"""Unlock template scaffold."""

from __future__ import annotations

from infenv.templates.base import NamedTemplate


class UnlockTemplate(NamedTemplate):
    template_name = "unlock"
    template_description = "Locked door and key; goal is to unlock the door."

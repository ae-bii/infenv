"""Door/key template scaffold."""

from __future__ import annotations

from infenv.templates.base import NamedTemplate


class DoorKeyTemplate(NamedTemplate):
    template_name = "door_key"
    template_description = "Two rooms, locked door, matching key."

"""Multi-room template scaffold."""

from __future__ import annotations

from infenv.templates.base import NamedTemplate


class MultiRoomTemplate(NamedTemplate):
    template_name = "multi_room"
    template_description = "A chain of rooms linked by doors."

"""Locked room template scaffold."""

from __future__ import annotations

from infenv.templates.base import NamedTemplate


class LockedRoomTemplate(NamedTemplate):
    template_name = "locked_room"
    template_description = "A locked room containing the target object."

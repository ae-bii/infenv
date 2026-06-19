"""Key corridor template scaffold."""

from __future__ import annotations

from infenv.templates.base import NamedTemplate


class KeyCorridorTemplate(NamedTemplate):
    template_name = "key_corridor"
    template_description = "A corridor with a hidden key and a locked target room."

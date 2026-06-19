"""Unlock-and-pickup template scaffold."""

from __future__ import annotations

from infenv.templates.base import NamedTemplate


class UnlockPickupTemplate(NamedTemplate):
    template_name = "unlock_pickup"
    template_description = "Unlock a door, then pick up the object behind it."

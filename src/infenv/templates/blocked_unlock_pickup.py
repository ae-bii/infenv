"""Blocked unlock-and-pickup template scaffold."""

from __future__ import annotations

from infenv.templates.base import NamedTemplate


class BlockedUnlockPickupTemplate(NamedTemplate):
    template_name = "blocked_unlock_pickup"
    template_description = "Unlock a blocked door and recover the object behind it."

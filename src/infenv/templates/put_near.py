"""Put-near template scaffold."""

from __future__ import annotations

from infenv.templates.base import NamedTemplate


class PutNearTemplate(NamedTemplate):
    template_name = "put_near"
    template_description = "Move one object next to another object."

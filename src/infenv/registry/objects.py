"""Object registry for InfEnv."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ObjectDef:
    """Definition of a supported object type."""

    type: str
    blocks_movement: bool = False
    pickupable: bool = False
    pushable: bool = False
    openable: bool = False
    lockable: bool = False
    dangerous: bool = False
    container: bool = False
    can_overlap: tuple[str, ...] = ()
    render_glyph: str = "?"


OBJECT_DEFS: dict[str, ObjectDef] = {
    "wall": ObjectDef("wall", blocks_movement=True, render_glyph="#"),
    "floor": ObjectDef("floor", render_glyph="."),
    "door": ObjectDef("door", blocks_movement=True, openable=True, lockable=True, render_glyph="D"),
    "key": ObjectDef("key", pickupable=True, render_glyph="k"),
    "ball": ObjectDef("ball", pickupable=True, render_glyph="b"),
    "box": ObjectDef("box", pickupable=True, pushable=True, container=True, render_glyph="B"),
    "goal": ObjectDef("goal", render_glyph="G"),
    "lava": ObjectDef("lava", dangerous=True, render_glyph="L"),
    "water": ObjectDef("water", dangerous=True, render_glyph="W"),
    "bridge": ObjectDef("bridge", render_glyph="="),
    "table": ObjectDef("table", blocks_movement=True, render_glyph="T"),
    "can": ObjectDef("can", pickupable=True, render_glyph="c"),
    "moving_obstacle": ObjectDef(
        "moving_obstacle",
        blocks_movement=True,
        dangerous=True,
        render_glyph="M",
    ),
    "distractor": ObjectDef("distractor", render_glyph="?"),
    "switch": ObjectDef("switch", render_glyph="S"),
}


def get_object_def(object_type: str) -> ObjectDef | None:
    """Return the registered object definition, if present."""
    return OBJECT_DEFS.get(object_type)


def is_known_object_type(object_type: str) -> bool:
    """Return whether an object type is registered."""
    return object_type in OBJECT_DEFS

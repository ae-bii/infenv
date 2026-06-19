"""Color registry for InfEnv."""

from __future__ import annotations

DEFAULT_COLORS: tuple[str, ...] = (
    "red",
    "blue",
    "green",
    "yellow",
    "purple",
    "grey",
    "orange",
    "brown",
    "pink",
    "white",
    "black",
)


def normalize_color(value: str | None) -> str | None:
    """Normalize a color string without rejecting custom values."""
    if value is None:
        return None

    normalized = value.strip().lower()
    return normalized or None


def is_known_color(value: str | None) -> bool:
    """Return whether the value is part of the preferred palette."""
    normalized = normalize_color(value)
    return normalized in DEFAULT_COLORS if normalized is not None else False

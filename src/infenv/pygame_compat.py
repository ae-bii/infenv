"""Helpers for importing pygame/minigrid without noisy upstream warnings."""

from __future__ import annotations

import importlib
import os
import warnings
from contextlib import contextmanager


@contextmanager
def suppress_pygame_pkg_resources_warning():
    """Suppress pygame's pkg_resources deprecation warning during import."""
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="pkg_resources is deprecated as an API\\.",
            category=UserWarning,
            module="pygame\\.pkgdata",
        )
        yield


def import_pygame():
    """Import pygame while suppressing its pkg_resources deprecation warning."""

    with suppress_pygame_pkg_resources_warning():
        return importlib.import_module("pygame")

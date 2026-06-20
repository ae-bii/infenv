"""Progress-bar helpers built on tqdm."""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from typing import TypeVar

from tqdm.auto import tqdm

T = TypeVar("T")


def progress_enabled(disable: bool | None = None) -> bool:
    """Return whether progress bars should be shown."""

    if disable is not None:
        return not disable
    if os.environ.get("INFENV_NO_PROGRESS") == "1":
        return False
    if os.environ.get("CI") == "true":
        return False
    return True


def track(
    iterable: Iterable[T],
    *,
    total: int | None = None,
    desc: str | None = None,
    disable: bool | None = None,
) -> Iterator[T]:
    """Yield items from an iterable with an optional tqdm progress bar."""

    if progress_enabled(disable):
        yield from tqdm(iterable, total=total, desc=desc)
        return
    yield from iterable


def status(message: str, *, disable: bool | None = None) -> None:
    """Emit a one-line status update when progress is enabled."""

    if not progress_enabled(disable):
        return
    tqdm.write(message)

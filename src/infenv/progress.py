"""Progress-bar helpers built on tqdm."""

from __future__ import annotations

import os
import sys
import threading
from contextlib import contextmanager
from collections.abc import Iterable, Iterator
from time import monotonic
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


@contextmanager
def spinner(
    message: str,
    *,
    disable: bool | None = None,
    interval: float = 0.1,
) -> Iterator[None]:
    """Display a lightweight terminal spinner while a block is running."""

    if not progress_enabled(disable):
        yield
        return

    frames = ("-", "\\", "|", "/")
    stop_event = threading.Event()
    lock = threading.Lock()
    line_width = 0
    start_time = monotonic()

    def _write_frame(frame: str) -> None:
        nonlocal line_width
        elapsed = monotonic() - start_time
        text = f"{frame} {message} [{elapsed:0.1f}s]"
        with lock:
            padding = max(0, line_width - len(text))
            sys.stderr.write("\r" + text + (" " * padding))
            sys.stderr.flush()
            line_width = max(line_width, len(text))

    def _run() -> None:
        index = 0
        while not stop_event.wait(interval):
            _write_frame(frames[index % len(frames)])
            index += 1

    _write_frame(frames[0])
    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop_event.set()
        thread.join()
        with lock:
            sys.stderr.write("\r" + (" " * line_width) + "\r")
            sys.stderr.flush()

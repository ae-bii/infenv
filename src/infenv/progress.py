"""Progress-bar helpers built on tqdm."""

from __future__ import annotations

import os
import sys
import threading
from contextlib import contextmanager
from collections.abc import Iterable, Iterator
from typing import TypeVar

from tqdm.auto import tqdm

T = TypeVar("T")

_CIRCLE_SPINNER_FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")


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


class BatchProgressDisplay:
    """Manage a global batch progress bar plus one child bar per job."""

    def __init__(
        self,
        *,
        total_jobs: int,
        max_steps: int,
        disable: bool | None = None,
    ) -> None:
        self._enabled = progress_enabled(disable)
        self._max_steps = max_steps
        self._lock = threading.Lock()
        self._labels: dict[int, str] = {}
        self._bars: dict[int, tqdm] = {}
        self._global_bar: tqdm | None = None
        if self._enabled:
            self._global_bar = tqdm(
                total=total_jobs,
                desc="batch",
                position=0,
                leave=True,
            )

    def close(self) -> None:
        if not self._enabled:
            return
        with self._lock:
            for index in sorted(self._bars, reverse=True):
                self._bars[index].close()
            self._bars.clear()
            if self._global_bar is not None:
                self._global_bar.close()
                self._global_bar = None

    def register_job(self, job_index: int, label: str) -> None:
        if not self._enabled:
            return
        with self._lock:
            self._labels[job_index] = label
            bar = tqdm(
                total=self._max_steps,
                desc=f"[{label}] queued",
                position=job_index + 1,
                leave=True,
                bar_format="{desc:<34} {bar} {n_fmt}/{total_fmt} {postfix}",
            )
            bar.set_postfix_str("waiting")
            self._bars[job_index] = bar

    def callback_for(self, job_index: int):
        def callback(event: dict[str, object]) -> None:
            self.update(job_index, event)

        return callback

    def update(self, job_index: int, event: dict[str, object]) -> None:
        if not self._enabled:
            return
        with self._lock:
            bar = self._bars.get(job_index)
            label = self._labels.get(job_index, f"job-{job_index}")
            if bar is None:
                return

            event_type = str(event.get("type", ""))
            if event_type == "planner_started":
                bar.set_description_str(f"[{label}] planning")
                bar.set_postfix_str("llm")
                bar.refresh()
                return
            if event_type == "planner_finished":
                template = str(event.get("template") or "unknown")
                bar.set_description_str(f"[{label}] planned")
                bar.set_postfix_str(f"template={template}")
                bar.refresh()
                return
            if event_type == "planner_failed":
                bar.set_description_str(f"[{label}] planner failed")
                bar.set_postfix_str("error")
                bar.refresh()
                return
            if event_type == "navigator_started":
                env_id = str(event.get("env_id") or "unknown")
                bar.set_description_str(f"[{label}] navigating")
                bar.set_postfix_str(env_id)
                bar.refresh()
                return
            if event_type == "step_finished":
                step_value = event.get("step", -1)
                step = -1
                if isinstance(step_value, str | int | float):
                    try:
                        step = int(step_value)
                    except ValueError:
                        step = -1
                target = min(max(step + 1, 0), self._max_steps)
                if target > bar.n:
                    bar.update(target - bar.n)
                action = str(event.get("action") or "unknown")
                reward_value = event.get("reward", 0.0)
                reward = 0.0
                if isinstance(reward_value, str | int | float):
                    try:
                        reward = float(reward_value)
                    except ValueError:
                        reward = 0.0
                bar.set_description_str(f"[{label}] step {target}/{self._max_steps}")
                bar.set_postfix_str(f"{action} r={reward:.2f}")
                bar.refresh()
                return
            if event_type == "run_failed":
                bar.set_description_str(f"[{label}] run failed")
                bar.set_postfix_str("error")
                bar.refresh()
                return
            if event_type == "run_cancelled":
                bar.set_description_str(f"[{label}] cancelled")
                bar.set_postfix_str("stopped")
                bar.refresh()
                return
            if event_type == "run_finished":
                steps_value = event.get("steps", 0)
                reward_value = event.get("total_reward", 0.0)
                success = bool(event.get("success"))
                steps = bar.n
                if isinstance(steps_value, str | int | float):
                    try:
                        steps = int(steps_value)
                    except ValueError:
                        steps = bar.n
                reward = 0.0
                if isinstance(reward_value, str | int | float):
                    try:
                        reward = float(reward_value)
                    except ValueError:
                        reward = 0.0
                target = min(max(steps, bar.n), self._max_steps)
                if target > bar.n:
                    bar.update(target - bar.n)
                state = "ok" if success else "fail"
                bar.set_description_str(f"[{label}] {state}")
                bar.set_postfix_str(f"steps={steps} r={reward:.2f}")
                bar.refresh()

    def finish_job(self, result_label: str) -> None:
        if not self._enabled:
            return
        with self._lock:
            if self._global_bar is None:
                return
            self._global_bar.update(1)
            self._global_bar.set_postfix_str(result_label)
            self._global_bar.refresh()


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

    stop_event = threading.Event()
    lock = threading.Lock()
    line_width = 0

    def _write_frame(frame: str) -> None:
        nonlocal line_width
        text = f"{frame} {message}"
        with lock:
            padding = max(0, line_width - len(text))
            sys.stderr.write("\r" + text + (" " * padding))
            sys.stderr.flush()
            line_width = max(line_width, len(text))

    def _run() -> None:
        index = 0
        while not stop_event.wait(interval):
            _write_frame(_CIRCLE_SPINNER_FRAMES[index % len(_CIRCLE_SPINNER_FRAMES)])
            index += 1

    _write_frame(_CIRCLE_SPINNER_FRAMES[0])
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

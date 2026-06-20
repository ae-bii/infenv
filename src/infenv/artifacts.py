"""Helpers for writing JSON, text, and image artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image
from pydantic import BaseModel


def ensure_dir(path: Path) -> None:
    """Create a directory and its parents if needed."""

    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: BaseModel | dict[str, Any] | list[Any]) -> None:
    """Write a JSON artifact."""

    ensure_dir(path.parent)
    if isinstance(payload, BaseModel):
        data = payload.model_dump(mode="json")
    else:
        data = payload
    path.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    """Write a plain text artifact."""

    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def save_frame(path: Path, frame: Any) -> None:
    """Save a rendered frame to disk."""

    ensure_dir(path.parent)
    image = Image.fromarray(frame)
    image.save(path)


def write_summary(path: Path, *, title: str, fields: dict[str, Any]) -> None:
    """Write a small markdown summary file."""

    lines = [f"# {title}", ""]
    for key, value in fields.items():
        lines.append(f"- **{key}**: {value}")
    lines.append("")
    write_text(path, "\n".join(lines))


def write_list_markdown(path: Path, *, title: str, lines: list[str]) -> None:
    """Write a markdown document from a title and bullet lines."""

    content = [f"# {title}", ""]
    content.extend(lines)
    content.append("")
    write_text(path, "\n".join(content))

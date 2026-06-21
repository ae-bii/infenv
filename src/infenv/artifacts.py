"""Helpers for writing JSON, text, and image artifacts."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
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


def save_gif(path: Path, frame_paths: list[Path], *, duration_ms: int = 150) -> bool:
    """Create an animated GIF from a sequence of saved frames."""

    valid_paths = [frame_path for frame_path in frame_paths if frame_path.exists()]
    if not valid_paths:
        return False

    ensure_dir(path.parent)
    frames = [Image.open(frame_path).convert("RGB") for frame_path in valid_paths]
    try:
        first, rest = frames[0], frames[1:]
        first.save(
            path,
            format="GIF",
            save_all=True,
            append_images=rest,
            duration=duration_ms,
            loop=0,
        )
    finally:
        for frame in frames:
            frame.close()
    return True


def save_mp4(path: Path, frame_paths: list[Path], *, fps: int = 8) -> bool:
    """Best-effort MP4 export via ffmpeg when available."""

    valid_paths = [frame_path for frame_path in frame_paths if frame_path.exists()]
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None or not valid_paths:
        return False

    ensure_dir(path.parent)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as handle:
        concat_path = Path(handle.name)
        for frame_path in valid_paths:
            escaped = str(frame_path.resolve()).replace("'", "'\\''")
            handle.write(f"file '{escaped}'\n")

    try:
        completed = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-r",
                str(fps),
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_path),
                "-vf",
                "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-pix_fmt",
                "yuv420p",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        return completed.returncode == 0 and path.exists()
    finally:
        concat_path.unlink(missing_ok=True)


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

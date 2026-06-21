from __future__ import annotations

import json

import numpy as np

from infenv.artifacts import save_frame, save_gif, write_json, write_summary, write_text


def test_artifacts_write_json_text_and_images(tmp_path) -> None:
    write_json(tmp_path / "payload.json", {"hello": "world"})
    write_text(tmp_path / "note.txt", "hello")
    save_frame(tmp_path / "frame.png", np.zeros((4, 4, 3), dtype=np.uint8))
    save_frame(tmp_path / "frame2.png", np.ones((4, 4, 3), dtype=np.uint8))
    assert save_gif(tmp_path / "run.gif", [tmp_path / "frame.png", tmp_path / "frame2.png"]) is True
    write_summary(tmp_path / "summary.md", title="Demo", fields={"a": 1})

    assert json.loads((tmp_path / "payload.json").read_text(encoding="utf-8"))["hello"] == "world"
    assert (tmp_path / "note.txt").read_text(encoding="utf-8") == "hello"
    assert (tmp_path / "frame.png").exists()
    assert (tmp_path / "run.gif").exists()
    assert "Demo" in (tmp_path / "summary.md").read_text(encoding="utf-8")

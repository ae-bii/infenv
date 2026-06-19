from __future__ import annotations

import json
from pathlib import Path

from infenv.actions import GridAction
from infenv.policies import ReplayPolicy


def test_replay_policy_replays_actions_from_trace(tmp_path: Path) -> None:
    trace_path = tmp_path / "trace.json"
    trace_path.write_text(json.dumps({"actions": ["UP", "LEFT"]}), encoding="utf-8")

    policy = ReplayPolicy(trace_path)
    policy.reset({"goal": {"type": "pickup", "target": "can_1"}})

    assert policy.act({}) == GridAction("UP")
    assert policy.act({}) == GridAction("LEFT")
    assert policy.act({}) == GridAction("WAIT")

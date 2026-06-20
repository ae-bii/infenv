from __future__ import annotations

from infenv.tui import _extract_generate_seed
from infenv.tui import _prepare_generate_request


def test_extract_generate_seed_strips_inline_seed_hint() -> None:
    prompt, seed = _extract_generate_seed("a door with a lock seed=17")

    assert prompt == "a door with a lock"
    assert seed == 17


def test_prepare_generate_request_uses_explicit_seed(monkeypatch) -> None:
    monkeypatch.setattr("infenv.tui._random_generate_seed", lambda: 99)

    prompt, seed = _prepare_generate_request("a door with a lock seed=7")

    assert prompt == "a door with a lock"
    assert seed == 7


def test_prepare_generate_request_uses_random_seed_when_unspecified(monkeypatch) -> None:
    seeds = iter([11, 22])
    monkeypatch.setattr("infenv.tui._random_generate_seed", lambda: next(seeds))

    prompt1, seed1 = _prepare_generate_request("a door with a lock")
    prompt2, seed2 = _prepare_generate_request("a door with a lock")

    assert prompt1 == "a door with a lock"
    assert prompt2 == "a door with a lock"
    assert seed1 == 11
    assert seed2 == 22

"""Package entry point for ``python -m infenv``."""

from __future__ import annotations

import sys

from infenv.cli import main


def run(argv: list[str] | None = None) -> int:
    """Run the CLI entry point, defaulting to help when no args are provided."""

    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        return main(["--help"])
    return main(args)


if __name__ == "__main__":
    raise SystemExit(run())

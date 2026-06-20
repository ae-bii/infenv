#!/usr/bin/env bash
set -euo pipefail

UV_CACHE_DIR=.uv-cache uv run python -m infenv agent \
  --prompt "make a door key task and navigate to the goal" \
  --llm-provider mock \
  --save-dir outputs/codex_demo "$@"

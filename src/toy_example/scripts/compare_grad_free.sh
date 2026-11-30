#!/usr/bin/env bash
# Neural belief-state BRT vs. grid 4D BRT at t = 0, c_0. Usage: compare_grad_free.sh [zone|no_zone]
set -euo pipefail
repo="$(cd "$(dirname "$0")/../../.." && pwd)"
export UV_CACHE_DIR=/data/leejr/.cache/uv UV_LINK_MODE=copy XLA_PYTHON_CLIENT_PREALLOCATE=false
cd "$repo/libraries/grad_free_reach"
uv run python -m toy_example.grad_free.compare "$repo/src/toy_example/.cache/one_obstacle/grad_free/${1:-zone}"

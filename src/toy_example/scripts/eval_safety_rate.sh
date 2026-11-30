#!/usr/bin/env bash
# BRT safe volume vs. worst-case rollout safety rate; extra args go to the module (e.g. --n 500 --cases nominal ekf).
set -euo pipefail
cd "$(dirname "$0")/../../.."
export UV_CACHE_DIR=/data/leejr/.cache/uv UV_LINK_MODE=copy XLA_PYTHON_CLIENT_PREALLOCATE=false
uv run python -m toy_example.evaluation.safety_rate "$@"

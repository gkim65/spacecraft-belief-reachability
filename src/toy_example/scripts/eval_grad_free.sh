#!/usr/bin/env bash
# Plain Dubins: grid robust BRT and the grad_free_reach BRTs (runs u, e) vs. adversarial rollouts.
# Usage: eval_grad_free.sh [run names, default: u e] [-- extra args, e.g. --n 5000]
set -euo pipefail
repo="$(cd "$(dirname "$0")/../../.." && pwd)"
runs=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do runs+=("$1"); shift; done; [ $# -gt 0 ] && shift
[ ${#runs[@]} -eq 0 ] && runs=(u e)
export UV_CACHE_DIR=/data/leejr/.cache/uv UV_LINK_MODE=copy XLA_PYTHON_CLIENT_PREALLOCATE=false
cd "$repo/libraries/grad_free_reach"
uv run python -m toy_example.evaluation.grad_free_rate --runs "${runs[@]}" "$@"

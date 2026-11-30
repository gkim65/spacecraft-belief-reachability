#!/usr/bin/env bash
# Neural BRT with libraries/grad_free_reach.
# Usage: train_grad_free.sh [u|e|zone|no_zone] [extra --opt KEY VALUE pairs, e.g. TRAIN.BATCH_SIZE 2048]
#   u, e: plain Dubins (dubins.ipynb) with the control box (U) or the perception error (E) as disturbance.
#   zone, no_zone: EKF belief-state Dubins with / without the dropout zone.
# Runs go to src/toy_example/.cache/one_obstacle/grad_free/<case>/.
set -euo pipefail
repo="$(cd "$(dirname "$0")/../../.." && pwd)"
case="${1:-u}"; shift || true
case "$case" in
  u) cls=dubins.DubinsControlBox; cfg=dubins ;;
  e) cls=dubins.DubinsPerception; cfg=dubins ;;
  zone) cls=belief_dubins.BeliefDubins; cfg=belief_dubins ;;
  no_zone) cls=belief_dubins.BeliefDubinsNoDropout; cfg=belief_dubins ;;
  *) echo "case must be u, e, zone or no_zone" >&2; exit 1 ;;
esac
export UV_CACHE_DIR=/data/leejr/.cache/uv UV_LINK_MODE=copy XLA_PYTHON_CLIENT_PREALLOCATE=false
cd "$repo/libraries/grad_free_reach"
uv run python train.py --config "$repo/src/toy_example/grad_free/$cfg.yaml" --opt \
  DYNAMICS.CLASS "toy_example.grad_free.$cls" \
  IO.OUTDIR "$repo/src/toy_example/.cache/one_obstacle/grad_free" IO.EXP_NAME "$case" "$@"

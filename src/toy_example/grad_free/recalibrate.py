"""Recompute the last window's inflation of a finished grad_free_reach run for another FINETUNE.FP_THRESHOLD.

The inflation only shifts the certified level (training never applies it), so it can be recalibrated post hoc.
This reruns the toolbox's own calibration (reachability/training/trainer.py, `_finalize_window`): full-horizon
rollouts of the run's policy from CALIB_BATCHES uniform batches, the same confusion metrics and quantile rule.
Writes <run>/inflation_fp<threshold>.json. Run from libraries/grad_free_reach.
"""

import argparse
import json
import os

import jax
import jax.numpy as jnp
import numpy as np
from configs import get_cfg_defaults
from flax import nnx
from reachability.training import Trainer  # noqa: F401  first, as train.py does (anchor <-> training import cycle)
from reachability.data.anchor import build_anchor_dataset_window
from reachability.eval.metrics import _unsafe_mask, confusion_metrics
from utils import find_latest_step, load_policy_net, load_value_net, make_dynamics


def inflation_path(run_dir: str, fp_threshold: float) -> str:
    return os.path.join(run_dir, f"inflation_fp{fp_threshold:g}.json")


def recalibrate(run_dir: str, fp_threshold: float, seed: int = 0) -> dict:
    cfg = get_cfg_defaults()
    cfg.merge_from_file(os.path.join(run_dir, "config.yaml"))
    dyn = make_dynamics(cfg)
    ckpt = os.path.join(run_dir, "checkpoints")
    step = find_latest_step(ckpt)
    value = load_value_net(cfg, dyn, nnx.Rngs(0), ckpt, step)
    policy = load_policy_net(cfg, dyn, nnx.Rngs(0), ckpt, step)
    window = int(round(cfg.GAME.TIME.T / cfg.GAME.TIME.WINDOW_TIME)) - 1
    _, snap = build_anchor_dataset_window(
        key=jax.random.PRNGKey(seed), num_data_batches=cfg.FINETUNE.CALIB_BATCHES, dyn=dyn, policy=policy,
        value_fn=value, cfg=cfg, terminal_time=window * cfg.GAME.TIME.WINDOW_TIME,
        full_horizon=bool(cfg.FINETUNE.FULL_HORIZON_MC))
    x, y, t = snap["x0"], snap["y0"], snap["t0"]
    b = cfg.TRAIN.BATCH_SIZE
    v = jnp.concatenate([value(x[i:i + b], t[i:i + b])["V"] for i in range(0, x.shape[0], b)])
    role = cfg.GAME.CONTROL_ROLE
    cm = confusion_metrics(v, y, role)
    fpr = float(cm["FPR"])
    mask = (~_unsafe_mask(v, role)) & _unsafe_mask(y, role)
    if fpr < fp_threshold:
        inflation = 0.0
    else:
        q = 1.0 - fp_threshold / fpr if role == "max" else fp_threshold / fpr
        inflation = -float(np.quantile(np.asarray(v[mask]), q))
    out = {"fp_threshold": fp_threshold, "window": window, "inflation": inflation, "FPR": fpr,
           "FP": int(cm["FP"]), "TN": int(cm["TN"]), "N": int(cm["N"]),
           "trained_inflation": float(np.asarray(value.net.inflations[...])[window])}
    with open(inflation_path(run_dir, fp_threshold), "w") as f:
        json.dump(out, f, indent=1)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--fp-threshold", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    for run in args.run_dirs:
        print(run, recalibrate(run, args.fp_threshold, args.seed))


if __name__ == "__main__":
    main()

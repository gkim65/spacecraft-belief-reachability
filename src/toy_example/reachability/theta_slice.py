"""BRT value on one θ slice, for every solver time (same storage as brt_sweep.py).

Keeping only the (x, y) slice at one θ is ~4 MB per BRT, versus ~1.6 GB for a full
GridValue with gradients, which makes ensembles of BRTs affordable.
V(t, x) < 0 means x reaches the obstacle within T - t.
"""

from dataclasses import dataclass
from pathlib import Path

import hj_reachability as hj
import numpy as np

from toy_example import cache
from toy_example.config import Config
from toy_example.grids.axes import nearest_axis_indices
from toy_example.reachability.grid_value import solve_values


@dataclass
class ThetaSlice:
    """
    V(t, x, y) at a fixed θ.

      - `values` — V on the slice, shape (T, n0, n1), times ascending (m)
      - `times` — solver times, ascending from 0 to the horizon (s)
      - `axes` — [x (m), y (m)]
      - `theta` — the θ grid node of the slice (rad)
    """

    values: np.ndarray
    times: np.ndarray
    axes: list[np.ndarray]
    theta: float

    def at(self, t: float) -> np.ndarray:
        """at(t) -> np.ndarray — V on the slice at the solver time nearest `t` (s), shape (n0, n1) (m)."""
        k = int(nearest_axis_indices(self.times, np.array([t]))[0])
        return self.values[k]


def slice_config(cfg: Config, kind: str, theta: float) -> dict:
    return {**cfg.to_dict(), "theta_slice": {"kind": kind, "theta": float(theta)}}


def path(cfg: Config, kind: str) -> Path:
    return cfg.cache_dir / f"theta_slice_{kind}.npz"


def build(cfg: Config, kind: str, dynamics: hj.Dynamics, theta: float = 0.0) -> ThetaSlice:
    """
        build(cfg, kind, dynamics, theta=0.0) -> ThetaSlice

    Solve the BRT for `dynamics` on `cfg`, keep the slice at the θ node nearest `theta`, and cache it.

      - `cfg` — experiment config (grid, obstacles, horizon)
      - `kind` — cache name, e.g. "passive"
      - `dynamics` — an hj Dynamics whose Hamiltonian defines the BRT
      - `theta` — heading of the slice (rad)

    Returns the `ThetaSlice`.
    """
    values, times, axes = solve_values(cfg, dynamics)
    k = int(nearest_axis_indices(axes[2], np.array([theta]))[0])
    ts = ThetaSlice(values[:, :, :, k].copy(), times, axes[:2], float(axes[2][k]))
    arrays = {"values": ts.values, "times": ts.times, "axis0": axes[0], "axis1": axes[1]}
    cache.save(path(cfg, kind), arrays, {"config": slice_config(cfg, kind, theta), "theta_node": ts.theta})
    return ts


def load(cfg: Config, kind: str) -> ThetaSlice:
    a, meta = cache.load(path(cfg, kind))
    return ThetaSlice(a["values"], a["times"], [a["axis0"], a["axis1"]], meta["theta_node"])

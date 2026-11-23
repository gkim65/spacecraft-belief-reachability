"""Ensemble of BRTs over obstacle-position offsets: one BRT per offset δ, same dynamics and controller.

The controller still believes the obstacle is at its nominal position; only the failure
function ℓ moves to the offset obstacle. With Gaussian weights w_k on a grid of offsets δ_k,

  p(t, x) = Σ_k w_k 1[V_δk(t, x) < 0]

is the probability of reaching the true obstacle within T - t when its position is
uncertain, N(nominal, σ² I). Only the θ slice is kept for each member (as brt_sweep.py).
"""

from dataclasses import dataclass, replace
from pathlib import Path

import hj_reachability as hj
import numpy as np
from tqdm import tqdm

from toy_example import cache
from toy_example.config import Circle, Config
from toy_example.grids.axes import nearest_axis_indices
from toy_example.reachability.grid_value import hj_grid, solve_values


@dataclass
class ObstacleEnsemble:
    """
    BRT slices for a grid of obstacle offsets.

      - `offsets` — obstacle offsets δ_k, shape (K, 2) (m)
      - `weights` — Gaussian weights w_k, shape (K,), summing to 1
      - `values` — V_δk on the θ slice, shape (K, T, n0, n1), times ascending (m)
      - `times` — solver times, ascending (s)
      - `axes` — [x (m), y (m)]
      - `theta` — the θ grid node of the slice (rad)
    """

    offsets: np.ndarray
    weights: np.ndarray
    values: np.ndarray
    times: np.ndarray
    axes: list[np.ndarray]
    theta: float

    def probability(self, t: float) -> np.ndarray:
        """probability(t) -> np.ndarray — p(t, x, y) = Σ w_k 1[V_δk(t) < 0] at the solver time nearest `t` (s), shape (n0, n1)."""
        k = int(nearest_axis_indices(self.times, np.array([t]))[0])
        # NOTE: clipped because the float sum of weights can exceed 1 by ~1e-16 where every member is unsafe
        return np.clip(np.tensordot(self.weights, (self.values[:, k] < 0).astype(float), axes=1), 0.0, 1.0)


def offset_grid(cfg: Config, sigma_m: float, n_sigma: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """
        offset_grid(cfg, sigma_m, n_sigma=3.0) -> (np.ndarray, np.ndarray)

    Obstacle offsets on the hj grid's (x, y) spacing out to at least `n_sigma` σ, with Gaussian weights.

      - `cfg` — experiment config, for the grid spacing
      - `sigma_m` — 1-sigma obstacle-position uncertainty, same on both axes (m)
      - `n_sigma` — half-width of the offset grid in units of σ

    Returns `(offsets, weights)`: shape (K, 2) (m) and (K,), the weights renormalized to sum to 1.

    NOTE: offsets that are whole multiples of the grid spacing shift the obstacle by whole
    cells, so for dynamics without control each member is the nominal BRT shifted exactly.
    """
    steps = [float(np.diff(np.asarray(c)).mean()) for c in hj_grid(cfg).coordinate_vectors[:2]]
    axes = [h * np.arange(-np.ceil(n_sigma * sigma_m / h), np.ceil(n_sigma * sigma_m / h) + 1) for h in steps]
    dx, dy = np.meshgrid(*axes, indexing="ij")
    offsets = np.stack([dx.ravel(), dy.ravel()], axis=-1)
    weights = np.exp(-0.5 * np.sum(offsets**2, axis=1) / sigma_m**2)
    return offsets, weights / weights.sum()


def shifted(cfg: Config, delta: np.ndarray) -> Config:
    """shifted(cfg, delta) -> Config — `cfg` with every obstacle moved by `delta` = (dx, dy) (m)."""
    obstacles = tuple(Circle(o.cx + float(delta[0]), o.cy + float(delta[1]), o.radius) for o in cfg.system.obstacles)
    return replace(cfg, system=replace(cfg.system, obstacles=obstacles))


def inflated(cfg: Config, rho_m: float) -> Config:
    """
        inflated(cfg, rho_m) -> Config

    `cfg` with every obstacle radius grown by `rho_m`: the worst case over true obstacle positions
    within `rho_m` of the believed one.

      - `cfg` — experiment config at the believed obstacle position
      - `rho_m` — radius of the disk of possible obstacle offsets (m)

    Returns the modified config.

    NOTE: this is the worst case only while the car's path does not depend on the offset (the
    controller acts on the believed position); then every offset in the disk is covered by radius R + rho_m.
    """
    obstacles = tuple(Circle(o.cx, o.cy, o.radius + rho_m) for o in cfg.system.obstacles)
    return replace(cfg, system=replace(cfg.system, obstacles=obstacles))


def ensemble_config(cfg: Config, kind: str, sigma_m: float, n_sigma: float, theta: float) -> dict:
    return {**cfg.to_dict(), "obstacle_ensemble": {"kind": kind, "sigma_m": float(sigma_m), "n_sigma": float(n_sigma), "theta": float(theta)}}


def path(cfg: Config, kind: str) -> Path:
    return cfg.cache_dir / f"obstacle_ensemble_{kind}.npz"


def build(cfg: Config, kind: str, dynamics: hj.Dynamics, sigma_m: float, n_sigma: float = 3.0, theta: float = 0.0) -> ObstacleEnsemble:
    """
        build(cfg, kind, dynamics, sigma_m, n_sigma=3.0, theta=0.0) -> ObstacleEnsemble

    Solve one BRT per obstacle offset with the same `dynamics`, keep the θ slice, and cache the ensemble.

      - `cfg` — experiment config at the nominal obstacle position
      - `kind` — cache name, e.g. "passive" or "nominal"
      - `dynamics` — hj Dynamics shared by all members (the controller is not re-solved)
      - `sigma_m` — 1-sigma obstacle-position uncertainty (m)
      - `n_sigma` — half-width of the offset grid in units of σ
      - `theta` — heading of the slice (rad)

    Returns the `ObstacleEnsemble`.
    """
    offsets, weights = offset_grid(cfg, sigma_m, n_sigma)
    slices = []
    for delta in tqdm(offsets, desc=f"ensemble {kind}"):
        values, times, axes = solve_values(shifted(cfg, delta), dynamics, progress_bar=False)
        k = int(nearest_axis_indices(axes[2], np.array([theta]))[0])
        slices.append(values[:, :, :, k].copy())
    ens = ObstacleEnsemble(offsets, weights, np.stack(slices), times, axes[:2], float(axes[2][k]))
    arrays = {"offsets": offsets, "weights": weights, "values": ens.values, "times": times, "axis0": axes[0], "axis1": axes[1]}
    cache.save(path(cfg, kind), arrays, {"config": ensemble_config(cfg, kind, sigma_m, n_sigma, theta), "theta_node": ens.theta})
    return ens


def load(cfg: Config, kind: str) -> ObstacleEnsemble:
    a, meta = cache.load(path(cfg, kind))
    return ObstacleEnsemble(a["offsets"], a["weights"], a["values"], a["times"], [a["axis0"], a["axis1"]], meta["theta_node"])
